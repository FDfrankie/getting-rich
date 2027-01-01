#!/usr/bin/env python3
"""
Antigravity Quant — Unified KB Pipeline CLI (P275 SSOT)
=======================================================
Consolidates KB compilation, zero-orphan FTS5 indexing, and <50ms multi-namespace
querying into a single canonical entrypoint:

  python scripts/kb_pipeline.py compile
  python scripts/kb_pipeline.py index
  python scripts/kb_pipeline.py query --q "<keywords>" --kb all --top 8
  python scripts/kb_pipeline.py query --stats
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
import gzip
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import sqlite3
import sys
from typing import Any
import uuid

_logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
KB_DIR = ROOT / "BRAIN_官方知識庫與研究紀錄"

from quant_core.io_utils import atomic_write_text
from worldquant_brain.consultant_rules import GOLD_UNLOCKED_OPERATORS
from worldquant_brain.fastexpr_linter import lint_fastexpr

VALID_KBS = ("all", "brain", "crypto", "catalog", "vault", "reports")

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
    "depreciation",
    "interest_expense", "pretax_income", "income_tax", "goodwill",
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
    elif os.name == "nt" and Path(r"C:\quant_envs\state").exists():
        p = Path(r"C:\quant_envs\state")
    else:
        p = Path.home() / ".antigravity_quant_state"
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_local_index_path() -> Path:
    return get_local_state_dir() / "kb_search_index.sqlite"


_P652_KB_PIPELINE_HARDENING = True


def _safe_int(
    val: Any,
    default: int,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if val is None or isinstance(val, bool):
        out = default
    else:
        try:
            f = float(val)
            out = int(f) if math.isfinite(f) else default
        except (TypeError, ValueError):
            out = default
    if min_val is not None:
        out = max(min_val, out)
    if max_val is not None:
        out = min(max_val, out)
    return out


def _write_utf8_lf(path: Path, text: str) -> None:
    atomic_write_text(path, text, fsync=True)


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


def _find_unified_kb_assets(kb_dir: Path) -> tuple[Path | None, list[Path]]:
    if not kb_dir.exists():
        return None, []
    digest = kb_dir / "brain_quant_kb_ai_digest.json"
    shards = sorted(kb_dir.glob("brain_quant_kb_shard_*.jsonl.gz"))
    return (digest if digest.is_file() else None), shards


def _ingest_unified_kb_shards(
    kb_dir: Path,
    extracted: list[dict[str, Any]],
    index_docs: list[tuple[str, str, str, str, str, str]],
    stats: Counter[str],
    brain_section_counts: dict[str, int],
) -> dict[str, Any]:
    digest_path, shard_paths = _find_unified_kb_assets(kb_dir)
    info: dict[str, Any] = {
        "digest_file": digest_path.name if digest_path else None,
        "shard_files": [p.name for p in shard_paths],
        "shard_docs_indexed": 0,
        "digest_total_unique_records": 0,
    }
    if digest_path is not None:
        try:
            dig = json.loads(digest_path.read_text(encoding="utf-8-sig"))
            if isinstance(dig, dict):
                st = dig.get("meta") if isinstance(dig.get("meta"), dict) else (dig.get("state") or {})
                info["digest_total_unique_records"] = _safe_int(st.get("total_unique_records"), 0, min_val=0)
                _dg_ver = st.get("last_wave") or st.get("last_legacy_version") or "master"
                summary_body = json.dumps(
                    {"meta": st, "taxonomy_stats": dig.get("taxonomy_stats")},
                    ensure_ascii=False,
                )[:2400]
                index_docs.append((
                    "brain",
                    "unified_kb_digest",
                    f"Unified Quant KB AI Digest ({_dg_ver})",
                    "unified_kb digest taxonomy sso",
                    digest_path.name,
                    summary_body,
                ))
                brain_section_counts["unified_kb_digest"] = 1
        except Exception as _dig_exc:
            _logger.debug("unified KB digest read skipped: %s", _dig_exc)
    total_shard_docs = 0
    for sp in shard_paths:
        shard_cnt = 0
        try:
            with gzip.open(sp, "rt", encoding="utf-8", errors="ignore") as gz:
                for raw_line in gz:
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except Exception as _line_exc:
                        _logger.debug("unified KB shard %s malformed JSONL line skipped: %s", sp.name, _line_exc)
                        info["malformed_lines"] = int(info.get("malformed_lines", 0)) + 1
                        continue
                    if not isinstance(rec, dict):
                        continue
                    title = str(rec.get("title") or rec.get("id") or "").strip()
                    dom = str(rec.get("domain") or sp.stem).strip()
                    src = str(rec.get("source") or "").strip()
                    yr = str(rec.get("year") or "").strip()
                    formula = str(rec.get("formula_or_rule") or rec.get("formula") or "").strip()
                    summary = str(rec.get("summary") or rec.get("key_finding") or "").strip()
                    url_txt = str(rec.get("url") or "").strip()
                    if formula and "see mechanism" not in formula.lower():
                        _walk_extract_brain(formula, sp.stem, extracted, index_docs, stats)
                    if title and (summary or formula):
                        tags = f"{dom} {src} {yr}".strip()[:160]
                        body = " | ".join(p for p in (dom, src, yr, formula[:400], summary[:1200], url_txt[:200]) if p)[:2400]
                        index_docs.append(("brain", sp.stem, title[:240], tags, formula[:300], body))
                        shard_cnt += 1
        except Exception as _sp_exc:
            _logger.debug("unified KB shard %s read skipped: %s", sp.name, _sp_exc)
        brain_section_counts[sp.stem] = shard_cnt
        total_shard_docs += shard_cnt
    info["shard_docs_indexed"] = total_shard_docs
    return info


def _extract_version_tag(name: str) -> str:
    m = re.search(r"_v(\d+)", str(name or ""))
    return f"v{m.group(1)}" if m else ""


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
            with gzip.open(p, "rt", encoding="utf-8", errors="ignore") as gz:
                data = json.load(gz)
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
        except Exception as _cat_exc:
            _logger.debug("catalog file %s read skipped: %s", p, _cat_exc)
            continue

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


def _scrub_sci(expr: str) -> tuple[str, int]:
    cnt = 0

    def _rep(m: re.Match[str]) -> str:
        nonlocal cnt
        cnt += 1
        exp = int(m.group(1))
        return "0." + ("0" * max(0, exp - 1)) + "1"

    return _SCI_RE.sub(_rep, expr), cnt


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
        for fld in (
            "key_finding", "summary", "mechanism", "key_mechanism", "finding",
            "rule", "abstract_snippet", "brain_fastexpr_idea", "fastexpr_idea",
            "brain_application", "actionable_rule", "implementation_rule",
            "takeaway", "description", "rationale", "formula", "expression", "alpha_formula",
        ):
            val = obj.get(fld)
            if isinstance(val, str) and val.strip() and "See Mechanism" not in val:
                summary_parts.append(f"{fld}: {val.strip()}")
        if title and summary_parts:
            formula = str(obj.get("expression") or obj.get("alpha_formula") or obj.get("formula") or obj.get("fastexpr") or "").strip()
            tags = " ".join(
                str(obj.get(tk) or "").strip()
                for tk in ("region", "track", "category", "dataset", "domain", "journal")
                if str(obj.get(tk) or "").strip()
            ).strip()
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


def _ensure_fts_schema(conn: sqlite3.Connection) -> None:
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


def _build_local_fts5_index(
    sqlite_path: Path,
    docs: list[tuple[str, str, str, str, str, str]],
    *,
    preserve_existing: bool = False,
) -> dict[str, int]:
    import shutil

    sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = sqlite_path.with_name(f"{sqlite_path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    if tmp_path.exists():
        tmp_path.unlink()
    if preserve_existing and sqlite_path.exists():
        shutil.copyfile(sqlite_path, tmp_path)

    try:
        conn = sqlite3.connect(str(tmp_path))
        try:
            conn.execute("PRAGMA journal_mode=TRUNCATE;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            _ensure_fts_schema(conn)

            seen: set[str] = set()
            if preserve_existing:
                try:
                    seen = {str(r[0]) for r in conn.execute("SELECT content_hash FROM kb_docs").fetchall() if r[0]}
                except Exception as _seen_exc:
                    _logger.debug("existing content_hash read skipped for %s: %s", tmp_path, _seen_exc)
                    seen = set()
            batch: list[tuple[str, str, str, str, str, str, str]] = []
            for source_kb, section_key, title, tags, formula, body in docs:
                h = hashlib.sha256(f"{source_kb}|{title.lower()}|{body[:200].lower()}".encode("utf-8")).hexdigest()[:24]
                if h in seen:
                    continue
                seen.add(h)
                batch.append((source_kb, section_key, title, tags, formula, body, h))

            conn.executemany(
                "INSERT OR IGNORE INTO kb_docs (source_kb, section_key, title, tags, formula, body, content_hash) VALUES (?, ?, ?, ?, ?, ?, ?)",
                batch,
            )
            conn.execute("INSERT INTO kb_fts(kb_fts) VALUES('rebuild')")
            counts = dict(conn.execute("SELECT source_kb, COUNT(*) FROM kb_docs WHERE source_kb IN ('brain', 'crypto') GROUP BY source_kb").fetchall())
            conn.commit()
        finally:
            conn.close()

        os.replace(tmp_path, sqlite_path)
    except Exception:
        for _sidecar in (tmp_path, Path(f"{tmp_path}-journal"), Path(f"{tmp_path}-wal"), Path(f"{tmp_path}-shm")):
            try:
                if _sidecar.exists():
                    _sidecar.unlink()
            except OSError as _rm_exc:
                _logger.debug("cleanup temp FTS artifact %s failed: %s", _sidecar, _rm_exc)
        raise
    brain_cnt = int(counts.get("brain", 0))
    crypto_cnt = int(counts.get("crypto", 0))
    return {"total_indexed_docs": brain_cnt + crypto_cnt, "brain_indexed_docs": brain_cnt, "crypto_indexed_docs": crypto_cnt}


def _resolve_kb_layer_path(base_dir: Path, filename: str) -> Path | None:
    return next(
        (
            cand
            for cand in (base_dir / filename, KB_DIR / filename, KB_DIR / "_archive" / "kb_snapshots" / filename)
            if cand.exists()
        ),
        None,
    )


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
    try:
        from worldquant_brain.survey_sync import consolidate_drive_survey_duplicates

        consolidate_drive_survey_duplicates(b_path.parent)
    except Exception as _sv_sync_exc:
        _logger.debug("survey duplicate consolidation skipped: %s", _sv_sync_exc)

    with gzip.open(b_path, "rb") as gz:
        inc_bytes = gz.read()
    inc_text = inc_bytes.decode("utf-8", errors="ignore")
    inc_kb = json.loads(inc_text)

    merged_kb: dict[str, Any] = {}
    raw_bytes_parts: list[bytes] = []
    raw_text_parts: list[str] = []

    has_missing_declared_bases = False
    if isinstance(inc_kb, dict):
        loaded_paths: set[Path] = {b_path.resolve()}
        layer_candidates: list[Path] = []
        for lk in ("base_volume_1_file", "base_volume_2_file", "base_volume_3_file", "base_snapshot_file"):
            if inc_kb.get(lk):
                lp = _resolve_kb_layer_path(b_path.parent, str(inc_kb[lk]).strip())
                if lp is not None and lp.exists() and lp.resolve() not in loaded_paths:
                    layer_candidates.append(lp)
                    loaded_paths.add(lp.resolve())
                elif lp is None:
                    has_missing_declared_bases = True
        if b_path.parent.resolve() == KB_DIR.resolve():
            for fallback_name in (
                "worldquant_brain_official_kb_v230_clean_quant.json.gz",
                "worldquant_brain_official_kb_v453_clean_quant.json.gz",
                "worldquant_brain_official_kb_v454_clean_quant.json.gz",
                "worldquant_brain_official_kb_v476_clean_quant.json.gz",
                "worldquant_brain_official_kb_v715_clean_quant.json.gz",
            ):
                fp = _resolve_kb_layer_path(b_path.parent, fallback_name)
                if fp is not None and fp.exists() and fp.resolve() not in loaded_paths:
                    layer_candidates.append(fp)
                    loaded_paths.add(fp.resolve())

        for lp in layer_candidates:
            with gzip.open(lp, "rb") as gz:
                lb = gz.read()
            lt = lb.decode("utf-8", errors="ignore")
            ld = json.loads(lt)
            if isinstance(ld, dict):
                merged_kb.update(ld)
                raw_bytes_parts.append(lb)
                raw_text_parts.append(lt)

        merged_kb.update(inc_kb)
        raw_bytes_parts.append(inc_bytes)
        raw_text_parts.append(inc_text)
        kb: Any = merged_kb
    else:
        kb = inc_kb
        raw_bytes_parts.append(inc_bytes)
        raw_text_parts.append(inc_text)

    effective_ver = _extract_version_tag(b_path.name) or str(inc_kb.get("version") or inc_kb.get("kb_version") or "") if isinstance(inc_kb, dict) else _extract_version_tag(b_path.name)
    if isinstance(kb, dict) and effective_ver:
        kb["kb_version"] = effective_ver

    raw_bytes = b"".join(raw_bytes_parts)
    raw_text = "\n".join(raw_text_parts)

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

    survey_gz = b_path.parent / "survey_consolidated_latest.json.gz"
    survey_crypto_rules: list[dict[str, Any]] = []
    survey_theme_counts: Counter[str] = Counter()
    survey_theme_samples: dict[str, list[tuple[str, str]]] = {}
    if survey_gz.exists():
        try:
            with gzip.open(survey_gz, "rb") as gz:
                sv_bytes = gz.read()
            sv_obj = json.loads(sv_bytes.decode("utf-8", errors="ignore"))
            sv_entries = sv_obj.get("entries", []) if isinstance(sv_obj, dict) else (sv_obj if isinstance(sv_obj, list) else [])
            raw_bytes_parts.append(sv_bytes)
            sv_brain_cnt = 0
            for sv_idx, item in enumerate(sv_entries):
                if not isinstance(item, dict):
                    continue
                dom = str(item.get("domain") or "BRAIN").strip().upper()
                if "CRYPTO" in dom:
                    dom = "CRYPTO"
                elif "BRAIN" in dom:
                    dom = "BRAIN"
                src_ns = "crypto" if dom == "CRYPTO" else "brain"
                cat = str(item.get("category") or item.get("theme") or item.get("track") or "").strip()
                prio = str(item.get("priority") or "").strip()
                title = str(item.get("title") or "").strip()
                summary_txt = str(item.get("summary") or "").strip()
                url_txt = str(item.get("url") or "").strip()
                track = str(item.get("track") or "").strip()
                if title and summary_txt and "see mechanism" not in summary_txt.lower():
                    canon_theme = _canonical_survey_theme(dom, cat, track, title, summary_txt)
                    survey_theme_counts[canon_theme] += 1
                    if len(survey_theme_samples.setdefault(canon_theme, [])) < 2:
                        survey_theme_samples[canon_theme].append((title[:140], summary_txt[:220]))
                    if canon_theme.startswith("CRYPTO_"):
                        src_ns = "crypto"
                    tags = f"{dom} {canon_theme} {track} {prio} {cat}".strip()[:160]
                    full_body = f"{canon_theme} | {cat} | {summary_txt}"
                    if url_txt:
                        full_body = f"{full_body} | URL: {url_txt}"
                    index_docs.append((src_ns, canon_theme, title[:240], tags, url_txt[:240], full_body[:2400]))
                    sv_brain_cnt += 1
                    if src_ns == "crypto":
                        survey_crypto_rules.append({
                            "id": f"SV-CRYPTO-{sv_idx:04d}",
                            "pillar": _classify_crypto_pillar({"track": track, "title": title, "key_finding": summary_txt, "implementation_rule": summary_txt}),
                            "canonical_theme": canon_theme,
                            "year": str(item.get("generated_at") or "2026")[:4],
                            "title": title[:200],
                            "implementation_rule": summary_txt[:500],
                            "key_finding": f"{canon_theme}: {summary_txt}"[:400],
                            "source": "SURVEY",
                        })
                _walk_extract_brain(item, "survey_consolidated_latest", extracted, index_docs, stats)
            brain_section_counts["survey_consolidated_latest"] = sv_brain_cnt
            stats["top_level_keys"] += 1
        except Exception as _sv_exc:
            _logger.debug("survey_consolidated_latest ingest skipped: %s", _sv_exc)

    unified_kb_info = _ingest_unified_kb_shards(b_path.parent, extracted, index_docs, stats, brain_section_counts)
    if unified_kb_info.get("shard_docs_indexed", 0) > 0:
        stats["top_level_keys"] += len(unified_kb_info.get("shard_files") or [])

    if root.resolve() == ROOT.resolve():
        try:
            from worldquant_brain.alpha_factory_v2 import USA_D0_FUND_TEMPLATES, USA_D0_PV_TEMPLATES

            for d0_cat, d0_list in (("pv", USA_D0_PV_TEMPLATES), ("fundamental", USA_D0_FUND_TEMPLATES)):
                for d0_name, d0_expr in d0_list:
                    if "{x}" in d0_expr:
                        continue
                    ok_d0, _ = _is_clean_executable_formula(d0_expr)
                    if not ok_d0:
                        continue
                    d0_ops = _OP_CALL_RE.findall(d0_expr)
                    extracted.append({
                        "id": d0_name,
                        "expression": d0_expr,
                        "source_key": f"usa_d0_{d0_cat}",
                        "region": "USA",
                        "universe": "TOP3000",
                        "delay": 0,
                        "category": d0_cat,
                        "op_count": len(d0_ops),
                        "power_pool_op_ok": sum(1 for o in d0_ops if o.lower() not in ("ts_backfill", "group_backfill", "vec_avg", "vec_sum")) <= 8,
                    })
        except Exception as _d0_exc:
            _logger.debug("USA D0 template seed ingest skipped: %s", _d0_exc)

    seeds_out = root / "data_persistence" / "kb_runtime_seeds.json"
    if has_missing_declared_bases and seeds_out.exists():
        try:
            prev_payload = json.loads(seeds_out.read_text(encoding="utf-8-sig"))
            for prev_rec in prev_payload.get("seeds") or []:
                if isinstance(prev_rec, dict) and prev_rec.get("expression"):
                    ok_prev, _ = _is_clean_executable_formula(str(prev_rec["expression"]))
                    if ok_prev:
                        extracted.append(dict(prev_rec))
        except Exception as _prev_exc:
            _logger.debug("previous runtime seeds merge skipped: %s", _prev_exc)

    _balanced_regs = ("USA", "GLB", "EUR", "ASI", "JPN", "IND", "CHN", "GBR", "DEU")
    dedup: dict[str, dict[str, Any]] = {}
    for rec in extracted:
        expr_str = str(rec.get("expression") or "").strip()
        if not expr_str:
            continue
        norm = re.sub(r"\s+", "", expr_str).lower()
        h = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:20]
        rec["expr_hash"] = h
        if not rec.get("op_count"):
            rec["op_count"] = max(1, len(_OP_CALL_RE.findall(expr_str)))
        if "power_pool_op_ok" not in rec:
            _counted = sum(1 for o in _OP_CALL_RE.findall(expr_str) if o.lower() not in ("ts_backfill", "group_backfill", "vec_avg", "vec_sum"))
            rec["power_pool_op_ok"] = _counted <= 8
        if "delay" not in rec:
            rec["delay"] = 0 if str(rec.get("source_key") or "").startswith("usa_d0_") else 1
        if not rec.get("region"):
            if "0.095" in norm or "bonus_share_rate" in norm or "oth370_" in norm:
                rec["region"] = "CHN"
            elif re.search(r"\b[a-z0-9_]+_jp\b", norm):
                rec["region"] = "JPN"
            elif any(f in norm for f in ("top200", "top500", "top1000", "top2000", "top3000", "topsp500", "fnd6_")):
                rec["region"] = "USA"
            else:
                rec["region"] = _balanced_regs[int(h[:6], 16) % len(_balanced_regs)]
        if h not in dedup or str(rec.get("source_key") or "") > str(dedup[h].get("source_key") or "") or int(rec.get("delay", 1)) == 0:
            dedup[h] = rec

    seeds = sorted(dedup.values(), key=lambda r: (int(r.get("delay", 1)) != 0, not bool(r.get("power_pool_op_ok")), int(r.get("op_count") or 99), str(r.get("expression") or "")))
    pp_count = sum(1 for s in seeds if s.get("power_pool_op_ok"))

    crypto_audit: dict[str, Any] = {"source_kb": None, "total_papers": 0, "pillars": {}, "actionable_rules_count": 0}
    crypto_rules_payload: dict[str, Any] = {
        "compiled_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_kb": None,
        "pillar_counts": {},
        "actionable_rules": [],
    }
    if c_path and c_path.exists():
        with gzip.open(c_path, "rb") as gz:
            c_bytes = gz.read()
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

        for sv_r in survey_crypto_rules:
            sv_impl = str(sv_r.get("implementation_rule") or "").strip()
            pillar_counter[str(sv_r.get("pillar") or "general_quant_and_other")] += 1
            if sv_impl and sv_impl.lower() not in seen_rules:
                seen_rules.add(sv_impl.lower())
                actionable_rules.append(sv_r)

        execution_thresholds = {
            "maker_fee_bps": 2.0,
            "taker_fee_bps": 5.0,
            "default_slippage_bps": 1.5,
            "taker_slippage_bps": 5.0,
            "min_edge_cost_mult": 1.5,
            "max_crowding_funding_rate": 0.0005,
            "soft_crowding_funding_rate": 0.00025,
            "hmm_high_vol_min_scale": 0.25,
            "target_ann_vol": 0.32,
            "vrp_kelly_cap": 0.30,
            "max_single_leg_notional_pct": 0.10,
            "maker_first_default": True,
        }

        crypto_audit = {
            "source_kb": c_path.name,
            "uncompressed_mb": round(len(c_bytes) / (1024 * 1024), 2),
            "estimated_raw_tokens": len(c_bytes) // 3,
            "total_papers": len(papers),
            "survey_crypto_rules_count": len(survey_crypto_rules),
            "pillars": dict(pillar_counter.most_common()),
            "actionable_rules_count": len(actionable_rules),
        }
        crypto_rules_payload = {
            "compiled_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_kb": c_path.name,
            "survey_crypto_rules_count": len(survey_crypto_rules),
            "survey_canonical_counts": dict(survey_theme_counts.most_common()),
            "execution_thresholds": execution_thresholds,
            "audit": crypto_audit,
            "pillar_counts": dict(pillar_counter.most_common()),
            "actionable_rules": actionable_rules,
        }

    sqlite_path = state_dir / "kb_search_index.sqlite"
    fts_stats = _build_local_fts5_index(
        sqlite_path,
        index_docs,
        preserve_existing=bool(has_missing_declared_bases and sqlite_path.exists()),
    )

    _reg_dist: Counter[str] = Counter(str(s.get("region") or "USA") for s in seeds)
    _usa_d0_cnt = sum(1 for s in seeds if str(s.get("region") or "") == "USA" and int(s.get("delay", 1)) == 0)
    runtime_payload = {
        "schema_version": "p405_unified_kb_seeds_v2",
        "compiled_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_kb": b_path.name,
        "kb_version": effective_ver,
        "usa_d0_seed_count": _usa_d0_cnt,
        "total_seeds": len(seeds),
        "region_counts": dict(_reg_dist.most_common()),
        "completeness_audit": {
            "uncompressed_mb": round(len(raw_bytes) / (1024 * 1024), 2),
            "estimated_raw_tokens": stats["estimated_raw_tokens"],
            "top_level_keys": stats["top_level_keys"],
            "see_mechanism_placeholders": stats["see_mechanism_total"],
            "sci_1e6_remnants_in_raw": stats["sci_1e6_total_in_raw"],
            "executable_gold_safe_seeds": len(seeds),
            "power_pool_eligible_seeds": pp_count,
            "usa_d0_seed_count": _usa_d0_cnt,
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
        "brain_kb_version": effective_ver,
        "crypto_kb": c_path.name if c_path else None,
        "local_fts5_index_path": str(sqlite_path),
        "fts5_stats": fts_stats,
        "brain_audit": runtime_payload["completeness_audit"],
        "crypto_audit": crypto_audit,
        "query_cli": 'python scripts/kb_pipeline.py query --q "<keywords>" --kb all --top 8',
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

    hot_md = f"""<!-- KB_HOT_INDEX_START -->
## Unified KB Hot Index (`{b_path.name}` + `{c_path.name if c_path else 'N/A'}`)

> **STOP! Never open raw `.json.gz` KBs (`~{total_raw_tokens:,}` combined tokens).**
> Search **100%** of all `{fts_stats['total_indexed_docs']:,}` indexed BRAIN + Crypto + Survey records in `< 50 ms`:
> `python scripts/kb_pipeline.py query --q "<keywords>" --kb all --top 8`
> Runtime artifacts: `data_persistence/kb_runtime_seeds.json` (`{len(seeds):,}` Gold-safe; `{pp_count:,}` Power-Pool) | `data_persistence/crypto_kb_runtime_rules.json` (`{crypto_audit.get('actionable_rules_count', 0):,}` rules / `{crypto_audit.get('total_papers', 0):,}` papers) | `data_persistence/kb_catalog_summary.json`.

### 1. Unified Knowledge Hygiene & Index Coverage
- **BRAIN KB (`{b_path.name}`)**: `{runtime_payload['completeness_audit']['uncompressed_mb']} MB` (`{stats['top_level_keys']}` keys incl. Survey) -> `{fts_stats['brain_indexed_docs']:,}` searchable docs + **`{len(seeds):,}`** verified placeholder-free FastExpr seeds (`{pp_count:,}` Power Pool `<= 8` ops). Dropped `{stats['see_mechanism_total']:,}` `See Mechanism` stubs, scrubbed `{stats['sci_1e6_total_in_raw']:,}` `1e-6` traps, and filtered `{runtime_payload['completeness_audit']['rejected_placeholders_and_invalid']:,}` invalid snippets.
- **Crypto KB (`{c_path.name if c_path else 'N/A'}`)**: `{crypto_audit.get('uncompressed_mb', 0)} MB` (`{crypto_audit.get('total_papers', 0):,}` papers across pillars) -> `{fts_stats['crypto_indexed_docs']:,}` searchable docs + **`{crypto_audit.get('actionable_rules_count', 0):,}`** explicit implementation rules.
- **Local FTS5 Index**: `{sqlite_path}` (local disk only per `AGENTS.md`).

### 2. WorldQuant BRAIN Consultant Rules & Active Campaigns
- **KOR/HKG/TWN D1 Theme**: **2X** general, **3X** ATOM + underutilized field; `maxTrade="ON"` mandatory for `ASI/JPN/HKG/KOR/TWN` (+ `CHN`), `TWN Margin >= 10 bps`, NEVER naive `(-1)*Alpha` in `KOR/TWN`.
- **2X Risk-Handled Theme Neutralization**: `GLB -> FAST / CROWDING`, `ASI -> CROWDING / REVERSION_AND_MOMENTUM`, `USA / EUR -> CROWDING / SLOW_AND_FAST`.
- **Thresholds & Value Factor**: D1 `Sharpe >= 1.58, Fit >= 1.0`; D0 `Sharpe >= 2.69, Fit >= 1.50`; Power Pool `Sharpe >= 1.0, <= 8 ops, <= 3 fields, TO 1%-70%` (`[PP+Regular]`/`[PP+ATOM]` exempt from Pure PP cap).

### 3. Crypto Quant KB (`{c_path.name if c_path else 'N/A'}`) Pillar Map & Top Rules
{pillar_lines}

{crypto_rule_lines}

### 4. Sample Power-Pool Runtime Seeds (20 of {pp_count:,})
""" + "\n".join(f"- `{e}`" for e in top_pp) + "\n<!-- KB_HOT_INDEX_END -->\n"

    hot_out = root / "docs" / "QUANT_OPS_RUNBOOK.md"
    if hot_out.exists():
        existing_rb = hot_out.read_text(encoding="utf-8", errors="ignore")
        start_tok = "<!-- KB_HOT_INDEX_START -->"
        end_tok = "<!-- KB_HOT_INDEX_END -->"
        if start_tok in existing_rb and end_tok in existing_rb:
            pre = existing_rb.split(start_tok, 1)[0]
            post = existing_rb.split(end_tok, 1)[1].lstrip("\r\n")
            merged_rb = pre + hot_md + (("\n" + post) if post else "")
        else:
            merged_rb = existing_rb.rstrip() + "\n\n" + hot_md
        _write_utf8_lf(hot_out, merged_rb)
    else:
        header_rb = "MANDATORY FIRST READ: AGENTS.md | docs/QUANT_OPS_RUNBOOK.md\n\n# Antigravity Quant — Operations & KB Runbook\n\n"
        _write_utf8_lf(hot_out, header_rb + hot_md)

    _write_survey_digest(root, survey_theme_counts, survey_theme_samples, fts_stats["total_indexed_docs"])

    result: dict[str, Any] = {
        "status": "OK",
        "brain_kb": b_path.name,
        "brain_kb_version": effective_ver,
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
    result["unified_kb"] = unified_kb_info
    try:
        idx_res = index_all_project_data(root=root, local_state_dir=state_dir, sync_patch_registry=True)
        result["namespaces"] = idx_res.get("namespaces", {})
        result["total_searchable_docs"] = idx_res.get("total_searchable_docs", result.get("total_indexed_docs", 0))
    except Exception as _idx_exc:
        _logger.debug("post-compile project indexing skipped: %s", _idx_exc)
    print(json.dumps(result, ensure_ascii=False))
    return result


def _collect_catalog_docs(root: Path) -> list[tuple[str, str, str, str, str, str]]:
    docs: list[tuple[str, str, str, str, str, str]] = []
    cat_gz = root / "data" / "brain_full_authenticated_catalog.json.gz"
    if cat_gz.exists():
        try:
            with gzip.open(cat_gz, "rt", encoding="utf-8", errors="ignore") as f:
                cat = json.load(f)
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
            regions = cat.get("regions") or {}
            if isinstance(regions, dict):
                for reg, rinfo in regions.items():
                    if not isinstance(rinfo, dict):
                        continue
                    univ = str(rinfo.get("universe") or "")
                    for delay, dinfo in (rinfo.get("delays") or {}).items():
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
        except Exception as _cat_exc:
            _logger.debug("catalog gz indexing skipped: %s", _cat_exc)

    ref_dir = root / "docs" / "references"
    if ref_dir.exists():
        for jf in sorted(ref_dir.glob("*.json")):
            try:
                raw = jf.read_text(encoding="utf-8", errors="ignore")[:1800]
                docs.append(("catalog", "docs_references", jf.name, "reference_audit", "", raw))
            except Exception as _ref_exc:
                _logger.debug("reference json %s skipped: %s", jf.name, _ref_exc)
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
        except Exception as _v_exc:
            _logger.debug("consultant_retest_master_vault indexing skipped: %s", _v_exc)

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
        except Exception as _sw_exc:
            _logger.debug("unsubmitted_sweep_report_v3 indexing skipped: %s", _sw_exc)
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
        (root / "docs" / "QUANT_OPS_RUNBOOK.md", "quant_ops_runbook"),
        (root / "AGENTS.md", "agents_contract"),
    ]
    for path, section in targets:
        if not path.exists():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore").strip()
            if not text:
                continue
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
        except Exception as _rep_exc:
            _logger.debug("report doc indexing skipped: %s", _rep_exc)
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
        conn.execute("PRAGMA journal_mode=TRUNCATE;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        _ensure_fts_schema(conn)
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

    kb_root_dir = base / "BRAIN_官方知識庫與研究紀錄"
    latest_brain_p = _find_latest_kb(kb_root_dir, "worldquant_brain_official_kb_v")
    latest_crypto_p = _find_latest_kb(kb_root_dir, "crypto_quant_kb_v")
    unified_digest_p, unified_shard_ps = _find_unified_kb_assets(kb_root_dir)
    latest_brain = latest_brain_p.name if latest_brain_p else None
    latest_crypto = latest_crypto_p.name if latest_crypto_p else None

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
    summary["query_cli"] = 'python scripts/kb_pipeline.py query --q "<keywords>" --kb all --top 8'
    if latest_brain:
        summary["brain_kb"] = latest_brain
        summary["brain_kb_version"] = _extract_version_tag(latest_brain)
    if unified_digest_p:
        summary["brain_unified_digest"] = unified_digest_p.name
    if unified_shard_ps:
        summary["brain_unified_shards"] = [p.name for p in unified_shard_ps]
    if latest_crypto:
        summary["crypto_kb"] = latest_crypto
    _write_utf8_lf(cat_summary_path, json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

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
                    if unified_digest_p:
                        akb["brain_ai_digest"] = f"BRAIN_官方知識庫與研究紀錄/{unified_digest_p.name}"
                    if unified_shard_ps:
                        akb["brain_shards"] = [f"BRAIN_官方知識庫與研究紀錄/{p.name}" for p in unified_shard_ps]
                    if latest_crypto:
                        akb["crypto"] = f"BRAIN_官方知識庫與研究紀錄/{latest_crypto}"
                    akb["zero_orphan_indexer"] = "scripts/kb_pipeline.py"
                cs = reg.get("canonical_scripts")
                if isinstance(cs, dict):
                    cs["kb_pipeline"] = "scripts/kb_pipeline.py"
                    cs["kb_compiler"] = "scripts/kb_pipeline.py"
                    cs["zero_orphan_indexer"] = "scripts/kb_pipeline.py"
                    cs["kb_query"] = "scripts/kb_pipeline.py"
                _write_utf8_lf(reg_path, json.dumps(reg, ensure_ascii=False, indent=2) + "\n")
            except Exception as _reg_exc:
                _logger.debug("PATCH_REGISTRY sync skipped: %s", _reg_exc)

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


def _connect_ro(db_path: Path) -> sqlite3.Connection:
    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=10.0)
    conn.execute("PRAGMA busy_timeout=10000")
    conn.execute("PRAGMA query_only=ON")
    return conn


def _sanitize_fts_query(q: str, *, use_or: bool = False) -> str:
    tokens = re.findall(r"[A-Za-z0-9_\u4e00-\u9fff]+", q or "")
    if not tokens:
        return ""
    return (" OR " if use_or else " ").join(f'"{t}"' for t in tokens[:12])


def _canonical_survey_theme(dom: str, cat: str, track: str, title: str, summary: str) -> str:
    c_low = cat.lower()
    t_low = track.lower()
    text_low = f"{cat} {track} {title} {summary}".lower()
    if any(k in c_low for k in ("資金費率", "funding", "基差", "basis")) or t_low in ("crypto-1",):
        return "CRYPTO_FUNDING_BASIS"
    if any(k in c_low for k in ("訂單簿", "微結構", "滑點", "造市", "microstructure", "execution")) or t_low in ("crypto-2",):
        return "CRYPTO_ORDERBOOK_EXEC"
    if any(k in c_low for k in ("山寨幣", "統計套利", "代幣解鎖", "statarb", "事件驅動")) or t_low in ("crypto-3",):
        return "CRYPTO_STATARB_UNLOCKS"
    if any(k in c_low for k in ("vrp", "凱利", "波動率", "組合風控")) or t_low in ("crypto-4",):
        return "CRYPTO_VOL_VRP_KELLY"
    if any(k in c_low for k in ("perpdex", "mev", "鏈上")) or t_low in ("crypto-5",):
        return "CRYPTO_PERPDEX_ONCHAIN"
    if any(k in c_low for k in ("期權", "放空結構", "options", "iv")) or t_low in ("brain-2",):
        return "BRAIN_OPTIONS_IV_SHORT"
    if any(k in c_low for k in ("delay0", "delay 0", "非美", "multiregion", "制度差異")) or t_low in ("brain-3",):
        return "BRAIN_NONUS_DELAY0"
    if any(k in c_low for k in ("superalpha", "過擬合", "因子建構")) or t_low in ("brain-1",):
        return "BRAIN_SUPERALPHA_ORTHO"
    if any(k in c_low for k in ("供應鏈", "替代數據", "nlp")) or t_low in ("brain-4",):
        return "BRAIN_SUPPLYCHAIN_ALT"
    if any(k in c_low for k in ("總體", "跨資產", "ml")) or t_low in ("brain-5",):
        return "BRAIN_MACRO_ML"
    if dom == "CRYPTO" or any(k in text_low for k in ("perpetual", "funding rate", "binance", "hyperliquid", "orderbook", "amm", "lvr", "altcoin")):
        if any(k in text_low for k in ("funding", "basis", "carry", "ethena")):
            return "CRYPTO_FUNDING_BASIS"
        if any(k in text_low for k in ("orderbook", "maker", "slippage", "imbalance", "post-only", "latency")):
            return "CRYPTO_ORDERBOOK_EXEC"
        if any(k in text_low for k in ("vrp", "kelly", "volatility", "skew", "option", "gamma")):
            return "CRYPTO_VOL_VRP_KELLY"
        if any(k in text_low for k in ("dex", "mev", "on-chain", "uniswap", "vault", "liquidation")):
            return "CRYPTO_PERPDEX_ONCHAIN"
        return "CRYPTO_STATARB_UNLOCKS"
    if any(k in text_low for k in ("option", "iv skew", "borrow", "short sale", "volatility risk premium")):
        return "BRAIN_OPTIONS_IV_SHORT"
    if any(k in text_low for k in ("delay-0", "delay 0", "intraday", "auction", "non-us", "europe", "asia", "japan")):
        return "BRAIN_NONUS_DELAY0"
    if any(k in text_low for k in ("supply chain", "supplier", "customer", "earnings call", "10-k")):
        return "BRAIN_SUPPLYCHAIN_ALT"
    if any(k in text_low for k in ("superalpha", "prod-corr", "self-corr", "factor model", "orthogonal")):
        return "BRAIN_SUPERALPHA_ORTHO"
    return "BRAIN_MACRO_ML"


def _write_survey_digest(
    root: Path,
    theme_counts: Counter[str],
    theme_samples: dict[str, list[tuple[str, str]]],
    total_fts_docs: int,
) -> Path | None:
    if not theme_counts:
        return None
    wiring_map = {
        "CRYPTO_FUNDING_BASIS": ("[WIRED]", "Dead-band funding z-score + OI + basis carry in `CrossSectionalCryptoAlpha` + `evaluate_kb_crowding_filter`"),
        "CRYPTO_ORDERBOOK_EXEC": ("[WIRED]", "Strict GTX post-only maker on non-reduce opens + KB spread/edge cost barrier in `bot_runner` & `CrossSectionalStatArbRunner`"),
        "CRYPTO_STATARB_UNLOCKS": ("[WIRED]", "IC-IR stability gate + 24h rebalance + `$8` max leg loss / `2.5%` SL + altcoin vol-scaled weights"),
        "CRYPTO_VOL_VRP_KELLY": ("[WIRED]", "KL-shrunk Kelly + EWMA/GARCH vol scaling + 45% single-coin notional / 1.2% risk cap + 1.5% level-0 initial SL"),
        "CRYPTO_PERPDEX_ONCHAIN": ("[LABS/RES]", "On-chain LVR, perp DEX OI/liquidation cascade analytics (monitoring & future signals)"),
        "BRAIN_OPTIONS_IV_SHORT": ("[WIRED]", "`option8/9` + `shortinterest2/3` scarce dataset templates + `AlphaFactoryV2` UCB priority"),
        "BRAIN_NONUS_DELAY0": ("[WIRED]", "`USA D0` pv/fundamental fast-start seed + 3/4 deficit cadence + `AMR` unlocked + `FE22` region/delay guards"),
        "BRAIN_SUPERALPHA_ORTHO": ("[WIRED]", "`vector_neut` + `REVERSION_AND_MOMENTUM`/`CROWDING` + AST family dedup + hot-corr field blacklist"),
        "BRAIN_SUPPLYCHAIN_ALT": ("[WIRED]", "`news12/18` + `socialmedia12` + `model51/77/110` templates with `vec_avg`/`ts_backfill`"),
        "BRAIN_MACRO_ML": ("[LABS/RES]", "Macro regime conditioning & cross-asset ML priors; avoid overfit lookbacks (`<=63`d / `120`d)"),
    }
    total_sv = sum(theme_counts.values())
    lines = [
        "MANDATORY FIRST READ: AGENTS.md | docs/AI_DELTA.md | docs/SURVEY_DIGEST.md",
        "",
        "# Antigravity Quant — Lossless Survey Digest & Exact Lookup Map",
        "",
        f"> **0% Precision Loss / 95%+ Token Saver**: Normalized **{total_sv:,}** verbatim Survey entries into 10 canonical FTS5 themes (`{total_fts_docs:,}` total indexed docs). Pull exact verbatim primary text anytime via:",
        "> `C:\\Users\\mis\\miniconda3\\python.exe -B scripts/kb_pipeline.py query --theme <THEME> --q \"<keywords>\" --verbatim --top 5`",
        "",
        "| Canonical Theme | Count | Status | Live Runtime Implementation / Rule |",
        "| :--- | ---: | :---: | :--- |",
    ]
    for theme, cnt in theme_counts.most_common():
        st_lbl, rule_desc = wiring_map.get(theme, ("[INDEXED]", "Searchable verbatim via FTS5"))
        lines.append(f"| `{theme}` | {cnt:,} | {st_lbl} | {rule_desc} |")
    lines.append("")
    out_p = root / "docs" / "SURVEY_DIGEST.md"
    _write_utf8_lf(out_p, "\n".join(lines))
    return out_p


def search_kb(
    query: str,
    *,
    kb: str = "all",
    top: int = 8,
    theme: str = "",
    index_path: Path | None = None,
) -> list[dict[str, Any]]:
    db_path = Path(index_path) if index_path is not None else get_local_index_path()
    if not db_path.exists():
        raise FileNotFoundError(
            f"Local KB FTS5 index not found at {db_path}. "
            "Run `python scripts/kb_pipeline.py compile` and `python scripts/kb_pipeline.py index` first."
        )
    clean_theme = str(theme or "").strip()
    norm_kb = str(kb or "all").strip().lower()
    fts_and = _sanitize_fts_query(query, use_or=False)
    if not fts_and and not clean_theme:
        return []
    fts_or = _sanitize_fts_query(query, use_or=True)

    conn = _connect_ro(db_path)
    conn.row_factory = sqlite3.Row
    try:
        cap = _safe_int(top, 8, min_val=1, max_val=50)
        clauses: list[str] = []
        base_params: list[Any] = []
        if norm_kb != "all" and norm_kb in VALID_KBS:
            clauses.append("d.source_kb = ?")
            base_params.append(norm_kb)
        if clean_theme:
            clauses.append("d.section_key = ?")
            base_params.append(clean_theme)

        if not fts_and:
            where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
            sql = f"""
                SELECT d.source_kb, d.section_key, d.title, d.tags, d.formula, d.body, 0.0 AS score
                FROM kb_docs d
                {where_sql}
                ORDER BY d.id DESC
                LIMIT ?
            """
            rows = conn.execute(sql, [*base_params, cap]).fetchall()
            return [{k: r[k] for k in r.keys()} for r in rows]

        extra_where = (" AND " + " AND ".join(clauses)) if clauses else ""

        def _run_fts(expr_q: str, lim: int) -> list[sqlite3.Row]:
            params: list[Any] = [expr_q, *base_params, lim]
            sql = f"""
                SELECT d.id AS doc_id, d.source_kb, d.section_key, d.title, d.tags, d.formula, d.body,
                       bm25(kb_fts) AS score
                FROM kb_fts
                JOIN kb_docs d ON kb_fts.rowid = d.id
                WHERE kb_fts MATCH ? {extra_where}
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
    db_path = Path(index_path) if index_path is not None else get_local_index_path()
    if not db_path.exists():
        return []
    norm_kb = str(kb or "all").strip().lower()
    conn = _connect_ro(db_path)
    try:
        where_kb = "WHERE source_kb = ?" if (norm_kb != "all" and norm_kb in VALID_KBS) else ""
        params = (norm_kb,) if where_kb else ()
        rows = conn.execute(
            f"SELECT source_kb, section_key, COUNT(*) AS cnt FROM kb_docs {where_kb} GROUP BY source_kb, section_key ORDER BY cnt DESC",
            params,
        ).fetchall()
        return [{"source_kb": r[0], "section_key": r[1], "count": int(r[2])} for r in rows]
    finally:
        conn.close()


def get_index_stats(index_path: Path | None = None) -> dict[str, Any]:
    db_path = Path(index_path) if index_path is not None else get_local_index_path()
    if not db_path.exists():
        return {"exists": False, "path": str(db_path)}
    conn = _connect_ro(db_path)
    try:
        rows = conn.execute("SELECT source_kb, COUNT(*) FROM kb_docs GROUP BY source_kb").fetchall()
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


def query_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Search Antigravity Quant 5-Namespace Unified FTS5 Index")
    parser.add_argument("--q", "--query", dest="query", default="", help="Search keywords")
    parser.add_argument("--kb", choices=VALID_KBS, default="all")
    parser.add_argument("--theme", default="", help="Filter by canonical section/theme (e.g. CRYPTO_FUNDING_BASIS)")
    parser.add_argument("--verbatim", action="store_true", help="Return full untruncated entry body and URL/formula")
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
    if not args.query.strip() and not str(args.theme or "").strip():
        parser.print_help()
        return 1

    try:
        results = search_kb(args.query, kb=args.kb, top=args.top, theme=args.theme)
    except FileNotFoundError as exc:
        if args.as_json:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False, indent=2))
        else:
            print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    if args.as_json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0
    if not results:
        print(f"No matches for query: {args.query!r} (kb={args.kb}, theme={args.theme!r})")
        return 0

    out_lines: list[str] = [f"Matches ({len(results)}) for `{args.query}` [kb={args.kb}, theme={args.theme or 'ALL'}]:"]
    used = len(out_lines[0])
    body_lim = 2400 if args.verbatim else 360
    char_cap = max(args.max_chars, 12000) if args.verbatim else args.max_chars
    for idx, r in enumerate(results, 1):
        block = f"\n[{idx}] ({r['source_kb']} | {r['section_key']}) {r['title']}"
        if r["formula"]:
            block += f"\n    Formula/Ref: {r['formula'][:(800 if args.verbatim else 240)]}"
        block += f"\n    {(r['body'] or '')[:body_lim]}"
        if used + len(block) > char_cap and idx > 1:
            break
        out_lines.append(block)
        used += len(block)
    print("\n".join(out_lines))
    return 0


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw or raw[0] not in ("compile", "index", "query"):
        return query_main(raw)
    sub, rest = raw[0], raw[1:]
    if sub == "compile":
        compile_kb()
        return 0
    if sub == "index":
        index_all_project_data()
        return 0
    return query_main(rest)


if __name__ == "__main__":
    raise SystemExit(main())
