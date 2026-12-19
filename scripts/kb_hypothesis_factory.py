#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from worldquant_brain.ai_tuned_pool_loader import compute_candidate_ev_score
from worldquant_brain.d0_and_ast_engine import ASTFamilyPruner, SQLiteEVPriorityQueue, skeleton_hash
from worldquant_brain.fastexpr_linter import lint_fastexpr
from worldquant_brain.local_alpha_prescreener import resolve_effective_corr_threshold, score_alpha_with_surrogate
from worldquant_brain.pre_sim_guard import PreSimSevenGateGuard

_SHARD_FILES = (
    "brain_quant_kb_shard_brain_and_practitioner.jsonl.gz",
    "brain_quant_kb_shard_journals_core_archive.jsonl.gz",
    "brain_quant_kb_shard_journals_recent_2024_2026.jsonl.gz",
)

_CRYPTO_KEYWORDS = (
    "crypto", "bitcoin", "btc", "eth", "perpetual", "funding rate", "basis",
    "open interest", "liquidation", "binance", "altcoin", "orderbook", "defi",
)

_FASTEXPR_CALL_RE = re.compile(
    r"\b(?:rank|zscore|winsorize|group_rank|group_zscore|group_neutralize|ts_decay_linear|"
    r"ts_rank|ts_zscore|ts_delta|ts_mean|ts_std_dev|ts_corr|vector_neut|hump|trade_when|"
    r"quantile|signed_power|divide|subtract)\s*\(",
    re.IGNORECASE,
)

_REGION_RE = re.compile(r"\b(USA|EUR|GBR|GLB|IND|DEU|ASI|JPN|CHN|AMR)\b")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _default_state_dir() -> Path:
    env_dir = (os.getenv("QUANT_LOCAL_STATE_DIR") or "").strip()
    if env_dir:
        return Path(env_dir)
    if os.name == "nt":
        return Path(r"C:\quant_envs\state")
    return Path.home() / ".antigravity_quant_state"


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def classify_kb_record(rec: Dict[str, Any]) -> str:
    track = str(rec.get("track") or "").upper()
    domain = str(rec.get("domain") or "").lower()
    text = f"{track} {domain} {rec.get('title') or ''} {rec.get('summary') or ''}".lower()
    if "CRYPTO" in track or any(kw in text for kw in _CRYPTO_KEYWORDS):
        return "CRYPTO_DERIVATIVES"
    return "BRAIN_EQUITY"


def _extract_balanced_expr(raw: str) -> str:
    s = str(raw or "").strip().strip("`").strip()
    if not s or len(s) > 420:
        return ""
    m = _FASTEXPR_CALL_RE.search(s)
    if not m:
        return ""
    start = m.start()
    depth = 0
    end = -1
    for i in range(start, len(s)):
        ch = s[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    if end <= start:
        return ""
    cand = s[start:end].strip()
    if len(cand) < 12 or cand.count("(") != cand.count(")"):
        return ""
    if any(bad in cand for bad in (";", "\n", "\r", "\\", "{", "}", "[", "]", "http", "://")):
        return ""
    return cand


def _infer_region_and_delay(rec: Dict[str, Any], expr: str) -> Tuple[str, int]:
    blob = f"{rec.get('domain') or ''} {rec.get('title') or ''} {rec.get('summary') or ''}".upper()
    m = _REGION_RE.search(blob)
    region = m.group(1) if m else "USA"
    delay = 0 if ("D0" in blob or "DELAY=0" in blob or "DELAY 0" in blob) else 1
    return region, delay


_REGION_UNIVERSE_MAP: Dict[str, str] = {
    "USA": "TOP3000",
    "GLB": "TOP3000",
    "EUR": "TOP2500",
    "JPN": "TOP1600",
    "ASI": "MINVOL1M",
    "CHN": "TOP2000U",
    "AMR": "TOP600",
    "IND": "TOP500",
    "GBR": "TOP500",
    "DEU": "TOP300",
}


def _default_settings(region: str, delay: int) -> Dict[str, Any]:
    reg_u = str(region or "USA").strip().upper()
    return {
        "instrumentType": "EQUITY",
        "region": reg_u,
        "universe": _REGION_UNIVERSE_MAP.get(reg_u, "TOP500"),
        "delay": delay,
        "decay": 4,
        "neutralization": "SUBINDUSTRY",
        "truncation": 0.04,
        "pasteurization": "ON",
        "unitHandling": "VERIFY",
        "nanHandling": "ON",
        "language": "FASTEXPR",
        "maxTrade": "ON" if reg_u in ("ASI", "JPN", "CHN") else "OFF",
    }


def _iter_digest_candidates(digest_path: Path) -> List[Dict[str, Any]]:
    if not digest_path.is_file():
        return []
    data = json.loads(digest_path.read_text(encoding="utf-8"))
    out: List[Dict[str, Any]] = []
    for item in data.get("distilled_fastexpr_and_rules_top120") or []:
        if isinstance(item, dict):
            out.append(item)
        elif isinstance(item, str):
            out.append({"id": f"digest_{len(out)}", "track": "BRAIN", "domain": "digest", "formula_or_rule": item})
    for item in data.get("latest_wave_651_highlights") or []:
        if isinstance(item, dict):
            out.append(item)
    return out


def _iter_shard_candidates(kb_dir: Path, max_per_shard: int) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    rows: List[Dict[str, Any]] = []
    scanned: Dict[str, int] = {}
    for name in _SHARD_FILES:
        path = kb_dir / name
        if not path.is_file():
            scanned[name] = 0
            continue
        cnt = 0
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if max_per_shard > 0 and cnt >= max_per_shard:
                    break
                cnt += 1
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if isinstance(rec, dict):
                    rows.append(rec)
        scanned[name] = cnt
    return rows, scanned


def run_kb_hypothesis_factory(
    kb_dir: Optional[Path | str] = None,
    queue_db_path: Optional[Path | str] = None,
    feedback_path: Optional[Path | str] = None,
    vault_path: Optional[Path | str] = None,
    out_report_path: Optional[Path | str] = None,
    max_per_shard: int = 3000,
    max_corr_risk: float = 0.72,
    max_ast_similarity: float = 0.80,
) -> Dict[str, Any]:
    kdir = Path(kb_dir) if kb_dir is not None else (BASE_DIR / "BRAIN_官方知識庫與研究紀錄")
    qdb = Path(queue_db_path) if queue_db_path is not None else (_default_state_dir() / "ev_priority_queue.db")
    fb_path = Path(feedback_path) if feedback_path is not None else (BASE_DIR / "data_persistence" / "failed_checks_feedback.json")
    vp_path = Path(vault_path) if vault_path is not None else (BASE_DIR / "data_persistence" / "qualified_alpha_formulas_vault.json")

    digest_path = kdir / "brain_quant_kb_ai_digest.json"
    digest_rows = _iter_digest_candidates(digest_path)
    shard_rows, shard_counts = _iter_shard_candidates(kdir, max_per_shard=max_per_shard)
    all_rows = digest_rows + shard_rows

    pruner = ASTFamilyPruner(max_similarity=max_ast_similarity)
    seeded_failures = 0
    if fb_path.is_file():
        try:
            fb = json.loads(fb_path.read_text(encoding="utf-8-sig"))
            fail_exprs = [str(r.get("expression") or "") for r in (fb.get("recent_failures") or []) if isinstance(r, dict) and r.get("expression")]
            seeded_failures = pruner.seed_failed(fail_exprs, prefix="FB")
        except (OSError, ValueError):
            seeded_failures = 0

    guard = PreSimSevenGateGuard(vault_path=vp_path, feedback_path=fb_path)
    queue = SQLiteEVPriorityQueue(qdb)

    class_counts: Counter[str] = Counter()
    reject_counts: Counter[str] = Counter()
    extracted_fastexpr = 0
    crypto_rules_seen = 0
    survivors: List[Dict[str, Any]] = []
    seen_expr_keys = set()

    try:
        for idx, rec in enumerate(all_rows):
            cls = classify_kb_record(rec)
            class_counts[cls] += 1
            raw_formula = str(rec.get("formula_or_rule") or rec.get("expression") or "")
            if cls == "CRYPTO_DERIVATIVES":
                if raw_formula.strip():
                    crypto_rules_seen += 1
                continue
            expr = _extract_balanced_expr(raw_formula)
            if not expr:
                continue
            extracted_fastexpr += 1
            region, delay = _infer_region_and_delay(rec, expr)
            dedup_key = f"{region}|{delay}|{expr}"
            if dedup_key in seen_expr_keys:
                reject_counts["DUPLICATE_IN_RUN"] += 1
                continue
            seen_expr_keys.add(dedup_key)
            settings = _default_settings(region, delay)
            rid = str(rec.get("id") or f"kb_{idx}")
            hyp_id = f"kbhyp_{hashlib.sha1((rid + '|' + dedup_key).encode('utf-8')).hexdigest()[:16]}"

            lr = lint_fastexpr(expr, settings, consultant_mode=True)
            if not lr.get("ok"):
                errs = lr.get("errors") or []
                reject_counts["LINT_FAIL"] += 1
                queue.record_negative(hyp_id, "KB_FACTORY", "LINT_FAIL", expression=expr, region=region, detail={"errors": errs[:5]})
                continue

            allowed, sim, matched = pruner.check(expr)
            if not allowed:
                reject_counts["AST_SIMILAR"] += 1
                queue.record_negative(hyp_id, "KB_FACTORY", "AST_SIMILAR", expression=expr, region=region, detail={"sim": sim, "matched": matched})
                continue

            g_res = guard.evaluate(expr, settings)
            if not g_res.get("passed"):
                g_reason = str(g_res.get("blocked_gate") or g_res.get("reason") or "BLOCKED")
                reject_counts["PRESIM_GUARD"] += 1
                queue.record_negative(hyp_id, "KB_FACTORY", f"PRESIM_GUARD:{g_reason}", expression=expr, region=region, detail={"guard_reason": g_reason, "detail": g_res.get("reason")})
                continue

            sr = score_alpha_with_surrogate(expr, region=region, dataset_id="kb_unified", delay=delay)
            pp = float(sr.get("pass_prob") or 0.0)
            cr = float(sr.get("corr_risk_prob") or 0.0)
            eff_corr_thr = resolve_effective_corr_threshold(max_corr_risk, sr)
            if eff_corr_thr > 0.0 and cr >= eff_corr_thr:
                reject_counts["SURROGATE_CORR_HIGH"] += 1
                queue.record_negative(hyp_id, "KB_FACTORY", "SURROGATE_CORR_HIGH", expression=expr, region=region, detail={"pass_prob": pp, "corr_risk_prob": cr, "eff_corr_thr": eff_corr_thr})
                continue

            pdef = 1.6 if region != "USA" else (1.5 if delay == 0 else 0.7)
            rval = 1.3 if region != "USA" else 1.0
            ev_score = compute_candidate_ev_score(pp, cr, pyramid_deficit=pdef, region_unlock_value=rval)
            est_sec = 18.0 if region in ("ASI", "JPN") else 12.0
            pruner.add(expr, item_id=hyp_id)
            survivors.append({
                "queue_id": hyp_id,
                "expression": expr,
                "region": region,
                "delay": delay,
                "dataset_id": "kb_unified",
                "settings": settings,
                "pass_prob": pp,
                "corr_risk_prob": cr,
                "ev_score": ev_score,
                "estimated_sec": est_sec,
                "ev_per_sec": ev_score / est_sec,
                "source": "KB_HYPOTHESIS_FACTORY",
                "skeleton_hash": skeleton_hash(expr),
            })

        enqueued = queue.enqueue_batch(survivors) if survivors else 0
        qstats = queue.stats()
    finally:
        queue.close()

    report: Dict[str, Any] = {
        "schema_version": 1,
        "updated_at_utc": _utc_now_iso(),
        "kb_dir": str(kdir),
        "queue_db_path": str(qdb),
        "digest_records_scanned": len(digest_rows),
        "shards_scanned": shard_counts,
        "total_records_scanned": len(all_rows),
        "seeded_failed_expressions": seeded_failures,
        "class_counts": dict(class_counts),
        "crypto_rules_seen": crypto_rules_seen,
        "extracted_fastexpr": extracted_fastexpr,
        "survivors_count": len(survivors),
        "enqueued_changes": int(enqueued),
        "reject_counts": dict(reject_counts),
        "queue_stats": qstats,
        "top_survivors_preview": sorted(survivors, key=lambda x: x["ev_per_sec"], reverse=True)[:10],
    }
    if out_report_path is not None:
        _atomic_write_json(Path(out_report_path), report)
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Unified KB -> Automated Hypothesis Verification Factory")
    parser.add_argument("--kb-dir", default="")
    parser.add_argument("--queue-db", default="")
    parser.add_argument("--max-per-shard", type=int, default=3000)
    parser.add_argument("--max-corr-risk", type=float, default=0.72)
    parser.add_argument("--max-ast-sim", type=float, default=0.80)
    parser.add_argument("--out", default=str(BASE_DIR / "data_persistence" / "kb_hypothesis_factory_report.json"))
    args = parser.parse_args(argv)
    report = run_kb_hypothesis_factory(
        kb_dir=args.kb_dir or None,
        queue_db_path=args.queue_db or None,
        out_report_path=args.out or None,
        max_per_shard=args.max_per_shard,
        max_corr_risk=args.max_corr_risk,
        max_ast_similarity=args.max_ast_sim,
    )
    print(json.dumps({k: v for k, v in report.items() if k != "top_survivors_preview"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
