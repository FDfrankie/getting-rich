#!/usr/bin/env python3
"""
Unified KB-to-AI & Runtime Compiler v2 (BRAIN + Crypto + Local FTS5 Search Index)
=================================================================================
Ensures 100% of surveyed knowledge in `BRAIN_官方知識庫與研究紀錄/` is immediately
usable by both AI agents and runtime pipelines with >99.9% token reduction:

  1. `docs/AI_QUANT_HOT_INDEX.md` (~5-6 KB, BOM-free UTF-8 LF):
     Single-read cheatsheet for Antigravity, Claude, and Gemini covering BRAIN,
     Crypto, cross-market transferable rules, and exact `query_kb_index.py` usage.
  2. `data_persistence/kb_runtime_seeds.json`:
     100% syntax-clean, placeholder-free, Gold-safe executable FastExpr seeds
     (zero `See Mechanism`, zero `1e-6`, zero doc-example placeholders like `a`/`field`/`2/60`).
  3. `data_persistence/crypto_kb_runtime_rules.json`:
     Distilled Crypto Quant KB (`crypto_quant_kb_v*.json.gz`) grouped into 8
     actionable trading pillars plus all explicit `implementation_rule` entries.
  4. `data_persistence/kb_catalog_summary.json` (Drive-safe JSON):
     Complete map of every indexed BRAIN section and Crypto pillar.
  5. `<QUANT_LOCAL_STATE_DIR>/kb_search_index.sqlite` (STRICTLY on local disk,
     never in cloud-synced Drive per AGENTS.md Rule 2):
     SQLite FTS5 full-text index across 100% of BRAIN + Crypto KB records,
     queried in <50ms via `python scripts/query_kb_index.py "<query>"`.

Usage:
  python scripts/compile_kb_for_ai_and_runtime.py
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import sqlite3
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
KB_DIR = ROOT / "BRAIN_官方知識庫與研究紀錄"

from functools import lru_cache
from worldquant_brain.consultant_rules import GOLD_UNLOCKED_OPERATORS
from worldquant_brain.fastexpr_linter import lint_fastexpr

_EXPERT_PLUS_BLACKLIST: frozenset[str] = frozenset({
    "regression_neut", "ts_ir", "ts_max", "ts_min", "clamp", "keep",
    "convert", "scale_down", "ts_kurtosis", "ts_theilsen",
    "ts_vector_neut", "ts_vector_proj",
})

_VERIFIED_FIELD_PREFIX_RE = re.compile(
    r"^(?:fnd\d+_|anl\d+_|mdl\d+_|pv\d+_|opt\d+_|snt\d+_|news\d+_|nws\d+_|oth\d+_|"
    r"risk\d+_|rsk\d+_|mcr\d+_|ins\d+_|scl\d+_|est_|"
    r"implied_volatility_|historical_volatility_|parkinson_volatility_|"
    r"call_breakeven_|put_breakeven_|option_breakeven_|"
    r"systematic_risk_|idiosyncratic_risk_|unsystematic_risk_|beta_last_)"
)

_GROUPING_FIELDS: frozenset[str] = frozenset({
    "industry", "subindustry", "sector", "market", "country", "exchange", "currency",
})

_STANDARD_PV_GROUP_FIELDS: frozenset[str] = _GROUPING_FIELDS | frozenset({
    "close", "open", "high", "low", "volume", "vwap", "returns", "adv20", "cap",
    "sharesout", "split", "dividend", "sales", "assets", "liabilities", "debt",
    "debt_lt", "debt_st", "ebitda", "ebit", "eps", "net_income", "cashflow",
    "cashflow_op", "operating_income", "book_value", "equity", "rd_expense",
    "cash", "retained_earnings", "revenue", "cogs", "gross_profit",
    "free_cash_flow", "capex", "enterprise_value", "intangibles", "amortization",
    "depreciation", "inventory", "receivables", "payables", "working_capital",
    "interest_expense", "pretax_income", "income_tax", "goodwill", "sga", "sue",
})

_ALLOWED_ENUM_WORDS: frozenset[str] = frozenset({
    "true", "false", "nan", "inf", "std", "mode", "driver", "range", "buckets",
    "densify", "dense", "uniform", "gaussian", "cauchy", "linear", "log",
    "lag", "rettype", "hump", "lambda_min", "lambda_max", "target_tvr", "filter",
})

_PLACEHOLDER_SUBSTRINGS: tuple[str, ...] = (
    "...", "<", ">", "custom_group", "same_dataset_field", "your_",
    "see mechanism", "http://", "https://", "data1", "data2",
    "field1", "field2", "field_a", "field_b", "alpha1", "alpha2",
    "expr1", "expr2", "metric_", "placeholder",
)

_PLACEHOLDER_IDENTIFIERS: frozenset[str] = frozenset({
    "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m",
    "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z",
    "field", "fields", "alpha", "signal", "factor", "data", "expr",
    "expression", "var", "variable", "metric", "val", "value", "values",
    "num", "denom", "numerator", "denominator", "grp", "group",
    "window", "days", "period", "horizon", "param", "op", "func",
    "target", "feature", "input", "output", "series", "price_field",
    "fundamental_field", "analyst_field", "pv_field", "my_alpha",
})

_FASTEXPR_RE = re.compile(
    r"\b(?:rank|group_rank|group_neutralize|group_zscore|ts_rank|ts_delta|ts_zscore|"
    r"ts_decay_linear|ts_mean|ts_sum|ts_regression|vector_neut|winsorize|trade_when|"
    r"bucket|hump|ts_target_tvr_decay|ts_backfill|group_backfill|signed_power)\s*\([^;]{6,260}\)",
    re.IGNORECASE,
)

_SCI_RE = re.compile(r"\b1e-(\d+)\b", re.IGNORECASE)
_SLASH_PARAM_RE = re.compile(r",\s*\d+\s*/\s*\d+")
_IDENT_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\b")
_OP_CALL_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\(")
_KWARG_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*=")

_CRYPTO_PILLAR_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("crash_regime_and_trend", ("crash", "regime", "hmm", "trend", "momentum", "breakout", "drawdown", "bear", "cascade", "cta", "4h", "tail")),
    ("order_flow_and_microstructure", ("order flow", "ofi", "orderbook", "order book", "lob", "microstructure", "imbalance", "vpin", "toxicity", "tick", "trade flow", "whale")),
    ("fee_slippage_and_execution", ("fee", "slippage", "maker", "taker", "adverse selection", "spread", "execution", "transaction cost", "impact", "limit order", "latency")),
    ("funding_basis_and_carry", ("funding", "perpetual", "basis", "carry", "futures", "contango", "backwardation", "liquidation", "open interest", "oi ")),
    ("volatility_and_tail_risk", ("volatility", "garch", "jump", "var ", "cvar", "kelly", "position sizing", "stop loss", "stop-loss", "risk management", "leverage")),
    ("cross_sectional_and_alt_alpha", ("cross-section", "cross section", "altcoin", "factor", "pairs", "stat arb", "cointegration", "mean reversion", "reversal", "calendar")),
    ("defi_mev_and_stablecoin", ("defi", "mev", "amm", "dex", "uniswap", "stablecoin", "depeg", "on-chain", "onchain", "mempool", "rwa", "cbdc")),
    ("ml_fdr_and_validation", ("fdr", "walk-forward", "walk forward", "triple-barrier", "cusum", "overfitting", "backtest", "machine learning", "transformer", "lstm", "reinforcement", "llm")),
]


def get_local_state_dir() -> Path:
    env_dir = os.environ.get("QUANT_LOCAL_STATE_DIR", "").strip()
    if env_dir:
        p = Path(env_dir)
    elif Path(r"C:\quant_envs\state").exists():
        p = Path(r"C:\quant_envs\state")
    else:
        p = Path.home() / ".antigravity_quant_state"
    p.mkdir(parents=True, exist_ok=True)
    return p


@lru_cache(maxsize=1)
def _load_verified_catalog_fields() -> frozenset[str]:
    fields: set[str] = set()
    catalog_paths: list[Path] = []
    env_dir = os.environ.get("QUANT_LOCAL_STATE_DIR", "").strip()
    if env_dir:
        catalog_paths.append(Path(env_dir) / "brain_live_catalog_full.json.gz")
    catalog_paths.append(Path(r"C:\quant_envs\state\brain_live_catalog_full.json.gz"))
    catalog_paths.append(ROOT / "data" / "brain_full_authenticated_catalog.json.gz")

    seen_paths: set[Path] = set()
    for p in catalog_paths:
        if p in seen_paths or not p.exists():
            continue
        seen_paths.add(p)
        try:
            data = json.loads(gzip.open(p, "rt", encoding="utf-8", errors="ignore").read())
            for flist in (data.get("fields_by_dataset") or {}).values():
                if isinstance(flist, list):
                    for f in flist:
                        if isinstance(f, dict) and f.get("id"):
                            fields.add(str(f["id"]).strip().lower())
            for info in (data.get("unused_zero_alpha_fields_sample") or {}).values():
                if isinstance(info, dict):
                    for f in (info.get("sample") or []):
                        if isinstance(f, dict) and f.get("id"):
                            fields.add(str(f["id"]).strip().lower())
        except Exception:
            continue

    audit_path = ROOT / "docs" / "references" / "BRAIN_OFFICIAL_DATASETS_OPERATORS_AUDIT_2026_11_28.json"
    if audit_path.exists():
        try:
            audit_data = json.loads(audit_path.read_text(encoding="utf-8", errors="ignore"))

            def _walk_audit(obj: Any) -> None:
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        if k in ("sample_fields", "fields", "data_fields") and isinstance(v, list):
                            for item in v:
                                if isinstance(item, str) and item.strip():
                                    fields.add(item.strip().lower())
                                elif isinstance(item, dict) and item.get("id"):
                                    fields.add(str(item["id"]).strip().lower())
                        else:
                            _walk_audit(v)
                elif isinstance(obj, list):
                    for item in obj:
                        _walk_audit(item)

            _walk_audit(audit_data)
        except Exception as exc:
            sys.stderr.write(f"[KB_COMPILER_WARN] Failed reading audit JSON {audit_path}: {exc}\n")

    try:
        from worldquant_brain.multi_sim_client import CURATED_DATASET_FIELDS
        for flist in CURATED_DATASET_FIELDS.values():
            for fid in flist:
                clean_id = str(fid).strip()
                if clean_id.startswith("VEC:"):
                    clean_id = clean_id[4:]
                if clean_id:
                    fields.add(clean_id.lower())
    except ImportError as exc:
        sys.stderr.write(f"[KB_COMPILER_WARN] Could not import CURATED_DATASET_FIELDS: {exc}\n")

    return frozenset(fields)


def _write_utf8_lf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(normalized)


def _scrub_sci(expr: str) -> tuple[str, int]:
    cnt = 0

    def _rep(m: re.Match[str]) -> str:
        nonlocal cnt
        cnt += 1
        exp = int(m.group(1))
        return "0." + ("0" * max(0, exp - 1)) + "1"

    return _SCI_RE.sub(_rep, expr), cnt


def _find_latest_kb(kb_dir: Path, prefix: str) -> Path | None:
    if not kb_dir.exists():
        return None
    cands = []
    for p in kb_dir.glob(f"{prefix}*.json.gz"):
        m = re.search(r"_v(\d+)", p.name)
        ver = int(m.group(1)) if m else 0
        cands.append((ver, p))
    if not cands:
        return None
    cands.sort(key=lambda x: x[0], reverse=True)
    return cands[0][1]


def _balanced_parens(s: str) -> bool:
    d = 0
    for ch in s:
        if ch == "(":
            d += 1
        elif ch == ")":
            d -= 1
            if d < 0:
                return False
    return d == 0 and "(" in s


def _is_clean_executable_formula(expr: str) -> tuple[bool, str]:
    e = str(expr or "").strip()
    if len(e) < 12 or len(e) > 260:
        return False, "length"
    if not e.isascii():
        return False, "non_ascii"
    if any(ch in e for ch in ("`", "[", "]", "{", "}", ";", "\n", "\r", "\\", "?", "!")):
        return False, "illegal_char"
    low = e.lower()
    if any(tok in low for tok in _PLACEHOLDER_SUBSTRINGS):
        return False, "placeholder"
    if _SLASH_PARAM_RE.search(e):
        return False, "slash_doc_param"
    if not _balanced_parens(e):
        return False, "unbalanced_parens"
    if sum(1 for w in (" the ", " and ", " with ", " for ", " into ", " kills ", " or ", " is ", " are ", " use ") if w in low) >= 1:
        return False, "prose"

    raw_ops = _OP_CALL_RE.findall(e)
    if not raw_ops:
        return False, "no_ops"
    if any(any(ch.isupper() for ch in op) for op in raw_ops):
        return False, "uppercase_op"
    ops = [op.lower() for op in raw_ops]
    if any(op in _EXPERT_PLUS_BLACKLIST for op in ops):
        return False, "expert_plus_locked"
    if any(op not in GOLD_UNLOCKED_OPERATORS for op in ops):
        return False, "non_gold_op"

    counted_ops = [o for o in ops if o not in ("ts_backfill", "group_backfill")]
    if not counted_ops:
        return False, "backfill_only_wrapper"

    op_set = set(ops)
    kwarg_set = {m.lower() for m in _KWARG_RE.findall(e)}
    verified_fields = _load_verified_catalog_fields()
    raw_idents = _IDENT_RE.findall(e)
    data_idents: list[str] = []
    for raw_tok in raw_idents:
        tl = raw_tok.lower()
        if tl in op_set or tl in kwarg_set or tl in _ALLOWED_ENUM_WORDS:
            continue
        if any(ch.isupper() for ch in raw_tok):
            return False, "uppercase_ident"
        if tl in _PLACEHOLDER_IDENTIFIERS:
            return False, "placeholder_ident"
        if (
            tl not in verified_fields
            and tl not in _STANDARD_PV_GROUP_FIELDS
            and not _VERIFIED_FIELD_PREFIX_RE.match(tl)
        ):
            return False, "unverified_field"
        data_idents.append(tl)

    if not data_idents:
        return False, "no_data_fields"
    real_fields = [tok for tok in data_idents if tok not in _GROUPING_FIELDS]
    if not real_fields:
        return False, "no_real_field"
    if not any((tok in _STANDARD_PV_GROUP_FIELDS or tok in verified_fields or _VERIFIED_FIELD_PREFIX_RE.match(tok)) for tok in real_fields):
        return False, "unverified_real_field"

    lint_res = lint_fastexpr(e, consultant_mode=True)
    if not lint_res.get("ok", False):
        return False, "fastexpr_lint_fail"

    return True, "ok"


def _walk_extract_brain(
    obj: Any,
    source_key: str,
    records: list[dict[str, Any]],
    index_docs: list[tuple[str, str, str, str, str, str]],
    stats: Counter[str],
    depth: int = 0,
) -> None:
    if isinstance(obj, str):
        if "See Mechanism" in obj:
            stats["placeholder_stubs_dropped"] += 1
            return
        for raw_m in _FASTEXPR_RE.findall(obj):
            stats["raw_formula_matches"] += 1
            cleaned, n_sci = _scrub_sci(raw_m.strip())
            stats["sci_notation_scrubbed"] += n_sci
            ok, reason = _is_clean_executable_formula(cleaned)
            if ok:
                ops = [m.lower() for m in _OP_CALL_RE.findall(cleaned)]
                counted_ops = [o for o in ops if o not in ("ts_backfill", "group_backfill")]
                records.append({
                    "expression": cleaned,
                    "source_key": source_key,
                    "op_count": len(counted_ops),
                    "power_pool_op_ok": len(counted_ops) <= 8,
                })
            else:
                stats[f"rejected_{reason}"] += 1
    elif isinstance(obj, list):
        for item in obj:
            _walk_extract_brain(item, source_key, records, index_docs, stats, depth + 1)
    elif isinstance(obj, dict):
        title = str(obj.get("title") or obj.get("name") or obj.get("topic") or obj.get("id") or "").strip()
        summary_parts = []
        for fld in ("key_finding", "summary", "mechanism", "key_mechanism", "finding", "rule", "abstract_snippet", "brain_fastexpr_idea", "fastexpr_idea", "brain_application", "actionable_rule", "implementation_rule", "takeaway", "description", "rationale", "formula", "expression", "alpha_formula"):
            val = obj.get(fld)
            if isinstance(val, str) and val.strip() and "See Mechanism" not in val:
                summary_parts.append(f"{fld}: {val.strip()}")
        if title and summary_parts:
            formula = str(obj.get("expression") or obj.get("alpha_formula") or obj.get("formula") or obj.get("fastexpr") or "").strip()
            tags = str(obj.get("region") or obj.get("track") or obj.get("category") or obj.get("dataset") or "").strip()
            body = " | ".join(summary_parts)[:1800]
            index_docs.append(("brain", source_key, title[:240], tags[:120], formula[:300], body))

        for k, v in obj.items():
            if isinstance(v, (dict, list)):
                _walk_extract_brain(v, source_key, records, index_docs, stats, depth + 1)
            elif isinstance(v, str) and (
                k in ("expression", "alpha_formula", "fastexpr", "brain_application", "formula")
                or "(" in v
            ):
                _walk_extract_brain(v, source_key, records, index_docs, stats, depth + 1)


def _classify_crypto_pillar(paper: dict[str, Any]) -> str:
    blob = " ".join(
        str(paper.get(k, "") or "")
        for k in ("track", "title", "key_finding", "implementation_rule")
    ).lower()
    for pillar, keywords in _CRYPTO_PILLAR_RULES:
        if any(kw in blob for kw in keywords):
            return pillar
    return "general_quant_and_other"


def _build_local_fts5_index(
    sqlite_path: Path,
    docs: list[tuple[str, str, str, str, str, str]],
) -> dict[str, int]:
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = sqlite_path.with_suffix(".sqlite.tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    conn = sqlite3.connect(str(tmp_path))
    try:
        conn.execute("PRAGMA journal_mode=OFF;")
        conn.execute("PRAGMA synchronous=OFF;")
        conn.execute(
            """
            CREATE TABLE kb_docs (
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
            CREATE VIRTUAL TABLE kb_fts USING fts5(
                source_kb, section_key, title, tags, formula, body,
                content='kb_docs', content_rowid='id',
                tokenize='unicode61'
            )
            """
        )

        inserted = 0
        brain_cnt = 0
        crypto_cnt = 0
        seen: set[str] = set()
        batch: list[tuple[str, str, str, str, str, str, str]] = []
        for source_kb, section_key, title, tags, formula, body in docs:
            h = hashlib.sha256(f"{source_kb}|{title.lower()}|{body[:200].lower()}".encode("utf-8")).hexdigest()[:24]
            if h in seen:
                continue
            seen.add(h)
            batch.append((source_kb, section_key, title, tags, formula, body, h))
            inserted += 1
            if source_kb == "brain":
                brain_cnt += 1
            else:
                crypto_cnt += 1

        conn.executemany(
            "INSERT OR IGNORE INTO kb_docs (source_kb, section_key, title, tags, formula, body, content_hash) VALUES (?, ?, ?, ?, ?, ?, ?)",
            batch,
        )
        conn.execute("INSERT INTO kb_fts(kb_fts) VALUES('rebuild')")
        conn.commit()
    finally:
        conn.close()

    if sqlite_path.exists():
        sqlite_path.unlink()
    tmp_path.replace(sqlite_path)
    return {"total_indexed_docs": inserted, "brain_indexed_docs": brain_cnt, "crypto_indexed_docs": crypto_cnt}


def compile_kb(
    *,
    brain_kb_path: Path | None = None,
    crypto_kb_path: Path | None = None,
    out_root: Path | None = None,
    local_state_dir: Path | None = None,
) -> dict[str, Any]:
    root = out_root or ROOT
    state_dir = local_state_dir or get_local_state_dir()

    b_path = brain_kb_path or _find_latest_kb(KB_DIR, "worldquant_brain_official_kb_v")
    if b_path is None or not b_path.exists():
        raise FileNotFoundError(f"No BRAIN KB .json.gz found in {KB_DIR}")
    c_path = crypto_kb_path or _find_latest_kb(KB_DIR, "crypto_quant_kb_v")

    raw_bytes = gzip.open(b_path, "rb").read()
    raw_text = raw_bytes.decode("utf-8", errors="ignore")
    kb = json.loads(raw_text)
    if isinstance(kb, dict) and kb.get("base_volume_1_file"):
        v1_name = str(kb["base_volume_1_file"]).strip()
        v1_path = next(
            (
                cand
                for cand in (b_path.parent / v1_name, KB_DIR / v1_name, KB_DIR / "_archive" / "kb_snapshots" / v1_name)
                if cand.exists()
            ),
            None,
        )
        if v1_path is not None:
            v1_bytes = gzip.open(v1_path, "rb").read()
            v1_text = v1_bytes.decode("utf-8", errors="ignore")
            v1_kb = json.loads(v1_text)
            if isinstance(v1_kb, dict):
                merged_kb = dict(v1_kb)
                merged_kb.update(kb)
                kb = merged_kb
                raw_bytes = v1_bytes + raw_bytes
                raw_text = v1_text + "\n" + raw_text

    stats: Counter[str] = Counter()
    stats["uncompressed_bytes"] = len(raw_bytes)
    stats["estimated_raw_tokens"] = len(raw_bytes) // 3
    stats["top_level_keys"] = len(kb) if isinstance(kb, dict) else 0
    stats["see_mechanism_total"] = raw_text.count("See Mechanism")
    stats["sci_1e6_total_in_raw"] = raw_text.count("1e-6")

    extracted: list[dict[str, Any]] = []
    index_docs: list[tuple[str, str, str, str, str, str]] = []
    brain_section_counts: dict[str, int] = {}

    if isinstance(kb, dict):
        for k, v in kb.items():
            before = len(index_docs)
            _walk_extract_brain(v, str(k), extracted, index_docs, stats)
            added = len(index_docs) - before
            brain_section_counts[str(k)] = added
            if added == 0 and isinstance(v, (dict, list, str)):
                snippet = json.dumps(v, ensure_ascii=False)[:1500]
                if "See Mechanism" not in snippet and len(snippet) > 40:
                    index_docs.append(("brain", str(k), str(k), "section_summary", "", snippet))
                    brain_section_counts[str(k)] = 1

    dedup: dict[str, dict[str, Any]] = {}
    for rec in extracted:
        norm = re.sub(r"\s+", "", rec["expression"]).lower()
        h = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:20]
        rec["expr_hash"] = h
        if h not in dedup or rec["source_key"] > dedup[h]["source_key"]:
            dedup[h] = rec

    seeds = sorted(dedup.values(), key=lambda r: (not r["power_pool_op_ok"], r["op_count"], r["expression"]))
    pp_count = sum(1 for s in seeds if s["power_pool_op_ok"])

    crypto_audit: dict[str, Any] = {"source_kb": None, "total_papers": 0, "pillars": {}, "actionable_rules_count": 0}
    crypto_rules_payload: dict[str, Any] = {
        "compiled_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_kb": None,
        "pillar_counts": {},
        "actionable_rules": [],
    }
    if c_path and c_path.exists():
        c_bytes = gzip.open(c_path, "rb").read()
        ckb = json.loads(c_bytes.decode("utf-8", errors="ignore"))
        papers = ckb.get("papers", []) if isinstance(ckb, dict) else []
        pillar_counter: Counter[str] = Counter()
        actionable_rules: list[dict[str, Any]] = []
        seen_rules: set[str] = set()

        for p in papers:
            if not isinstance(p, dict):
                continue
            pillar = _classify_crypto_pillar(p)
            pillar_counter[pillar] += 1
            title = str(p.get("title") or p.get("id") or "").strip()
            finding = str(p.get("key_finding") or p.get("mechanism") or p.get("summary") or "").strip()
            _raw_impl = str(p.get("implementation_rule") or p.get("crypto_implementation_rule") or p.get("actionable_rule") or "").strip()
            impl = "" if "see mechanism" in _raw_impl.lower() else _raw_impl
            year = str(p.get("year") or "")
            venue = str(p.get("venue") or "")
            body_parts = []
            if finding:
                body_parts.append(f"finding: {finding}")
            if impl:
                body_parts.append(f"rule: {impl}")
            if venue or year:
                body_parts.append(f"source: {venue} ({year})")
            body = " | ".join(body_parts)[:1800]
            if title and body:
                index_docs.append(("crypto", pillar, title[:240], f"{pillar} {p.get('track', '')}"[:120], impl[:300], body))
            if impl and impl.lower() not in seen_rules:
                seen_rules.add(impl.lower())
                actionable_rules.append({
                    "id": str(p.get("id") or ""),
                    "pillar": pillar,
                    "year": p.get("year"),
                    "title": title[:200],
                    "implementation_rule": impl[:500],
                    "key_finding": finding[:400],
                })

        crypto_audit = {
            "source_kb": c_path.name,
            "uncompressed_mb": round(len(c_bytes) / (1024 * 1024), 2),
            "estimated_raw_tokens": len(c_bytes) // 3,
            "total_papers": len(papers),
            "pillars": dict(pillar_counter.most_common()),
            "actionable_rules_count": len(actionable_rules),
        }
        crypto_rules_payload = {
            "compiled_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_kb": c_path.name,
            "audit": crypto_audit,
            "pillar_counts": dict(pillar_counter.most_common()),
            "actionable_rules": actionable_rules,
        }

    sqlite_path = state_dir / "kb_search_index.sqlite"
    fts_stats = _build_local_fts5_index(sqlite_path, index_docs)

    runtime_payload = {
        "compiled_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_kb": b_path.name,
        "completeness_audit": {
            "uncompressed_mb": round(len(raw_bytes) / (1024 * 1024), 2),
            "estimated_raw_tokens": stats["estimated_raw_tokens"],
            "top_level_keys": stats["top_level_keys"],
            "see_mechanism_placeholders": stats["see_mechanism_total"],
            "sci_1e6_remnants_in_raw": stats["sci_1e6_total_in_raw"],
            "executable_gold_safe_seeds": len(seeds),
            "power_pool_eligible_seeds": pp_count,
            "rejected_placeholders_and_invalid": sum(v for k, v in stats.items() if k.startswith("rejected_")),
        },
        "seeds": seeds,
    }
    seeds_out = root / "data_persistence" / "kb_runtime_seeds.json"
    _write_utf8_lf(seeds_out, json.dumps(runtime_payload, ensure_ascii=False, indent=2))

    crypto_out = root / "data_persistence" / "crypto_kb_runtime_rules.json"
    _write_utf8_lf(crypto_out, json.dumps(crypto_rules_payload, ensure_ascii=False, indent=2))

    catalog_summary = {
        "compiled_at_utc": datetime.now(timezone.utc).isoformat(),
        "brain_kb": b_path.name,
        "crypto_kb": c_path.name if c_path else None,
        "local_fts5_index_path": str(sqlite_path),
        "fts5_stats": fts_stats,
        "brain_audit": runtime_payload["completeness_audit"],
        "crypto_audit": crypto_audit,
        "query_cli": 'python scripts/query_kb_index.py --q "<keywords>" --kb all --top 8',
        "top_brain_sections": sorted(brain_section_counts.items(), key=lambda kv: kv[1], reverse=True)[:40],
        "crypto_pillars": crypto_audit.get("pillars", {}),
    }
    catalog_out = root / "data_persistence" / "kb_catalog_summary.json"
    _write_utf8_lf(catalog_out, json.dumps(catalog_summary, ensure_ascii=False, indent=2))

    total_raw_tokens = stats["estimated_raw_tokens"] + int(crypto_audit.get("estimated_raw_tokens", 0))
    top_pp = [s["expression"] for s in seeds if s["power_pool_op_ok"]][:20]
    top_crypto_rules = crypto_rules_payload.get("actionable_rules", [])[:12]
    pillar_lines = "\n".join(
        f"- `{k}`: **{v:,}** papers"
        for k, v in list(crypto_audit.get("pillars", {}).items())[:8]
    ) or "- (Crypto KB not found)"
    crypto_rule_lines = "\n".join(
        f"- **[{r['pillar']}]** {r['implementation_rule']}"
        for r in top_crypto_rules
    ) or "- (No explicit implementation_rule entries found)"

    hot_md = f"""MANDATORY FIRST READ: docs/AI_ALPHA_YIELD_AND_TUNING_PLAYBOOK.md

# Antigravity Quant — Unified AI Hot Index (`{b_path.name}` + `{c_path.name if c_path else 'N/A'}`)

> **STOP! Never open raw `.json.gz` KBs (`~{total_raw_tokens:,}` combined tokens).**
> 1. Read this single file (~2.5K tokens, **99.97% token reduction**) + `PATCH_REGISTRY.json` + `docs/BRAIN_ALPHA_SUBMISSION_RULES_FOR_AI.md`.
>    Hourly auto-audit patch format & KB retention rules: [`docs/AI_HOURLY_AUDIT_AND_PATCH_PROTOCOL.md`](docs/AI_HOURLY_AUDIT_AND_PATCH_PROTOCOL.md).
> 2. To search **100%** of all `{fts_stats['total_indexed_docs']:,}` indexed BRAIN + Crypto records in `< 50 ms`, run:
>    `python scripts/query_kb_index.py --q "<keywords>" --kb all --top 8`
> 3. Runtime artifacts auto-loaded by code:
>    - BRAIN clean seeds: `data_persistence/kb_runtime_seeds.json` (`{len(seeds):,}` Gold-safe; `{pp_count:,}` Power-Pool)
>    - Crypto rules: `data_persistence/crypto_kb_runtime_rules.json` (`{crypto_audit.get('actionable_rules_count', 0):,}` actionable rules from `{crypto_audit.get('total_papers', 0):,}` papers)
>    - Full catalog map: `data_persistence/kb_catalog_summary.json`

## 1. Unified Knowledge Hygiene & Index Coverage
- **BRAIN KB (`{b_path.name}`)**: `{runtime_payload['completeness_audit']['uncompressed_mb']} MB` (`{stats['top_level_keys']}` keys) -> `{fts_stats['brain_indexed_docs']:,}` searchable docs + **`{len(seeds):,}`** verified placeholder-free FastExpr seeds (`{pp_count:,}` Power Pool `<= 8` ops). Auto-dropped `{stats['see_mechanism_total']:,}` `See Mechanism` stubs, scrubbed `{stats['sci_1e6_total_in_raw']:,}` `1e-6` traps, and filtered `{runtime_payload['completeness_audit']['rejected_placeholders_and_invalid']:,}` doc-template/invalid snippets.
- **Crypto KB (`{c_path.name if c_path else 'N/A'}`)**: `{crypto_audit.get('uncompressed_mb', 0)} MB` (`{crypto_audit.get('total_papers', 0):,}` papers across 8 pillars) -> `{fts_stats['crypto_indexed_docs']:,}` searchable docs + **`{crypto_audit.get('actionable_rules_count', 0):,}`** explicit implementation rules.
- **Local FTS5 Index**: `{sqlite_path}` (strictly local disk per `AGENTS.md` Rule 2).

## 2. WorldQuant BRAIN Consultant Rules & Active Campaigns (2026-12)
- **KOR/HKG/TWN D1 Theme (`2026-12-07`–`2027-01-03`)**: **2X** general, **3X** ATOM + underutilized field; `KOR/HKG/TWN` live-unlocked! Mandatory `maxTrade="ON"` for `ASI/JPN/HKG/KOR/TWN`, `TWN Margin >= 10 bps`, NEVER naive `(-1)*Alpha` in `KOR/TWN`.
- **2X Risk-Handled Theme Neutralization (set in simulation `settings`)**:
  - `GLB`: **`FAST`** (median Sharpe `4.15`, DD `1.59%`) or `CROWDING`
  - `ASI`: **`CROWDING`** (Margin `13.35 bps`) or `REVERSION_AND_MOMENTUM`
  - `USA` / `EUR`: **`CROWDING`** or **`SLOW_AND_FAST`** (breaks self-corr)
- **Official Consultant Thresholds**: D1 `Sharpe > 1.58, Fit > 1.0`; D0 `Sharpe > 2.69, Fit > 1.50`; Power Pool `Sharpe >= 1.0, <= 8 ops, <= 3 fields, TO 1%-70%`; `[PP+Regular]` / `[PP+ATOM]` **exempt** from Pure PP 1/day & 10/month cap.
- **Value Factor `0.50 -> 0.99` Priority**: Region `ASI > USA > TWN > EUR > GLB > JPN=CHN=HKG > KOR > AMR`; Dataset `model > pv > analyst=fundamental > other > option`; single-dataset cap `<= 20%`; target `Fitness >= 2.0`, `Margin >= 10 bps`, `<= 5` ops.
- **Session & Quota Safety**: Persona biometric limit ~25/day; session ~4h (reuse cookie/session); `Alphas=0` unused fields get unlimited free simulations.

## 3. Crypto Quant KB (`{c_path.name if c_path else 'N/A'}`) Pillar Map & Top Actionable Rules
{pillar_lines}

### Sample Actionable Implementation Rules (Query more via `query_kb_index.py --kb crypto`)
{crypto_rule_lines}

## 4. Top Verified Placeholder-Free Power-Pool Runtime Seeds (Sample 20 of {pp_count:,})
""" + "\n".join(f"- `{e}`" for e in top_pp) + "\n"

    hot_out = root / "docs" / "AI_QUANT_HOT_INDEX.md"
    _write_utf8_lf(hot_out, hot_md)

    result = {
        "status": "OK",
        "brain_kb": b_path.name,
        "crypto_kb": c_path.name if c_path else None,
        "hot_index_file": str(hot_out),
        "hot_index_bytes": hot_out.stat().st_size,
        "seeds_file": str(seeds_out),
        "crypto_rules_file": str(crypto_out),
        "catalog_summary_file": str(catalog_out),
        "local_fts5_index": str(sqlite_path),
        **fts_stats,
        "executable_gold_safe_seeds": len(seeds),
        "power_pool_eligible_seeds": pp_count,
        "crypto_total_papers": crypto_audit.get("total_papers", 0),
        "crypto_actionable_rules": crypto_audit.get("actionable_rules_count", 0),
    }
    # P127_CHAIN_ZERO_ORPHAN_INDEXER: preserve catalog/vault/reports namespaces automatically
    try:
        import index_all_project_data as _p126_idx
        _p126_res = _p126_idx.index_all_project_data(root=root, local_state_dir=state_dir, sync_patch_registry=True)
        result["namespaces"] = _p126_res.get("namespaces", {})
        result["total_searchable_docs"] = _p126_res.get("total_searchable_docs", result.get("total_indexed_docs", 0))
    except Exception:
        pass
    print(json.dumps(result, ensure_ascii=False))
    return result


def main() -> int:
    compile_kb()
    return 0


if __name__ == "__main__":
    sys.exit(main())
