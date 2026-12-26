from __future__ import annotations
import logging
_logger = logging.getLogger(__name__)

import argparse
import json
import os
import re
import shutil
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from data_persistence.state_paths import resolve_sqlite_path
from quant_core.io_utils import atomic_write_text
from worldquant_brain.ai_tuned_pool_loader import _candidate_hash, _normalize_expr
from worldquant_brain.fastexpr_linter import lint_fastexpr
from worldquant_brain.shared_constants import NON_FIELD_TOKENS, UNIVERSAL_PV_FIELDS

LOCKED_REGIONS: frozenset[str] = frozenset({"KOR", "TWN", "HKG"})
_DATE_RE = re.compile(r"(\d{8})")
_IDENT_RE = re.compile(r"\b([a-z][a-z0-9_]{3,})\b")


def _extract_fields(expr: str) -> set[str]:
    out: set[str] = set()
    for tok in _IDENT_RE.findall(str(expr or "").lower()):
        if (
            tok in NON_FIELD_TOKENS
            or tok in UNIVERSAL_PV_FIELDS
            or tok.startswith(("ts_", "group_", "vec_"))
        ):
            continue
        out.add(tok)
    return out


def _load_corr_blacklist(repo_root: Path) -> set[tuple[str, str]]:
    fb_path = repo_root / "data_persistence" / "failed_checks_feedback.json"
    if not fb_path.exists():
        return set()
    try:
        data = json.loads(fb_path.read_text(encoding="utf-8-sig"))
    except Exception:
        return set()
    counts: Counter[tuple[str, str]] = Counter()
    for row in data.get("recent_failures") or []:
        if not isinstance(row, dict):
            continue
        codes = {str(c).upper() for c in (row.get("failed_codes") or [])}
        status = str(row.get("status") or "").upper()
        if not (codes & {"PROD_CORRELATION", "SELF_CORRELATION"} or status == "FAILED_CORR"):
            continue
        reg = str(row.get("region") or (row.get("settings") or {}).get("region") or "USA").strip().upper()
        expr = str(row.get("expression") or "")
        for fld in _extract_fields(expr):
            counts[(reg, fld)] += 1
    return {k for k, v in counts.items() if v >= 2}


def _load_ingested_hashes(repo_root: Path, db_path: Path | None = None) -> set[str]:
    candidates: list[Path] = []
    if db_path is not None:
        candidates.append(Path(db_path))
    else:
        try:
            resolved = Path(resolve_sqlite_path("ALPHA_VAULT_DB_PATH", "alpha_vault.db", repo_root / "data_persistence" / "alpha_vault.db"))
            candidates.append(resolved)
        except Exception as _srm_exc:
            _logger.debug("Suppressed %s at archive_and_prune_ai_tuned_pool.py:%d: %s", type(_srm_exc).__name__, 76, _srm_exc)
        local_default = repo_root / "data_persistence" / "alpha_vault.db"
        if local_default not in candidates:
            candidates.append(local_default)
    hashes: set[str] = set()
    for db_p in candidates:
        if not db_p.exists() or not db_p.is_file():
            continue
        try:
            conn = sqlite3.connect(f"file:{db_p}?mode=ro", uri=True, timeout=2.0)
            try:
                cur = conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name='ai_tuned_ingest_history'"
                )
                if cur.fetchone() is None:
                    continue
                for (h,) in conn.execute("SELECT candidate_hash FROM ai_tuned_ingest_history"):
                    if h:
                        hashes.add(str(h))
            finally:
                conn.close()
        except Exception:
            continue
    return hashes


def _date_bucket(filename: str) -> str:
    m = _DATE_RE.search(filename)
    return m.group(1) if m else "undated"


def _move_to_archive(src: Path, archive_root: Path, bucket: str) -> Path:
    dst_dir = archive_root / bucket
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / src.name
    if dst.exists():
        dst = dst_dir / f"{src.stem}_dup{src.suffix}"
    shutil.move(str(src), str(dst))
    return dst


def archive_and_prune_pool(
    repo_root: Path,
    *,
    keep_latest: int = 8,
    max_untested_hours: float = 48.0,
    dry_run: bool = False,
    vault_db_path: Path | None = None,
) -> dict[str, Any]:
    pool_dir = repo_root / "ai_tuned_alphas"
    archive_root = pool_dir / "_archive"
    allow_prune = str(os.getenv("BRAIN_ALLOW_AI_POOL_PRUNE", "0") or "").strip().lower() in ("1", "true", "yes")
    is_live_repo = repo_root.resolve() == _REPO_ROOT.resolve()
    if is_live_repo and (not dry_run) and (not allow_prune):
        return {
            "ok": False,
            "blocked_reason": "ZERO_PRUNING_POLICY_ACTIVE",
            "hint": "Set BRAIN_ALLOW_AI_POOL_PRUNE=1 explicitly or pass --dry-run.",
            "total_batch_files_before": 0,
            "archived_stale_files": 0,
            "archived_exhausted_files": 0,
            "active_files_after": 0,
            "candidates_before": 0,
            "candidates_after": 0,
            "pruned_reasons": {},
        }
    stats: dict[str, Any] = {
        "total_batch_files_before": 0,
        "archived_stale_files": 0,
        "archived_exhausted_files": 0,
        "active_files_after": 0,
        "candidates_before": 0,
        "candidates_after": 0,
        "pruned_reasons": Counter(),
    }
    if not pool_dir.exists():
        stats["pruned_reasons"] = dict(stats["pruned_reasons"])
        return stats

    batch_files = sorted(
        pool_dir.glob("ai_tuned_batch_*.json"),
        key=lambda p: (p.name, p.stat().st_mtime),
        reverse=True,
    )
    stats["total_batch_files_before"] = len(batch_files)
    keep_n = max(1, int(keep_latest))
    age_cutoff = time.time() - max(1.0, float(max_untested_hours)) * 3600.0

    unlock_gm = str(os.getenv("BRAIN_UNLOCK_GRANDMASTER", "false") or "").strip().lower() in ("1", "true", "yes")
    corr_blacklist = _load_corr_blacklist(repo_root)
    ingested_hashes = _load_ingested_hashes(repo_root, db_path=vault_db_path)
    seen_exact: set[tuple[str, str]] = set()
    lint_cache: dict[tuple[str, int, str], bool] = {}
    active_kept = 0

    for idx_file, af in enumerate(batch_files):
        try:
            st_stat = af.stat()
        except OSError:
            continue
        if idx_file >= keep_n and st_stat.st_mtime < age_cutoff:
            if not dry_run:
                _move_to_archive(af, archive_root, _date_bucket(af.name))
            stats["archived_stale_files"] += 1
            continue

        try:
            raw = json.loads(af.read_text(encoding="utf-8-sig"))
        except Exception:
            if not dry_run:
                _move_to_archive(af, archive_root, "corrupt")
            stats["archived_exhausted_files"] += 1
            continue

        is_dict = isinstance(raw, dict)
        items = raw.get("candidates") if is_dict else raw
        if not isinstance(items, list):
            if not dry_run:
                _move_to_archive(af, archive_root, "corrupt")
            stats["archived_exhausted_files"] += 1
            continue

        cleaned: list[Any] = []
        for item in items:
            if not isinstance(item, dict):
                stats["pruned_reasons"]["invalid_item"] += 1
                continue
            stats["candidates_before"] += 1
            st = item.get("settings") if isinstance(item.get("settings"), dict) else {}
            reg = str(st.get("region") or item.get("region") or "USA").strip().upper()
            neut = str(st.get("neutralization") or "SUBINDUSTRY").strip().upper()
            decay = int(st.get("decay") if st.get("decay") is not None else 4)
            trunc = float(st.get("truncation") if st.get("truncation") is not None else 0.08)
            delay = int(st.get("delay") if st.get("delay") is not None else 1)
            expr = str(item.get("expression") or item.get("regular") or "").strip()

            if (not unlock_gm) and reg in LOCKED_REGIONS:
                stats["pruned_reasons"]["locked_region"] += 1
                continue
            chash = _candidate_hash(reg, expr, decay, neut, trunc)
            if chash in ingested_hashes:
                stats["pruned_reasons"]["already_tested"] += 1
                continue
            norm_expr = _normalize_expr(expr)
            ekey = (reg, norm_expr)
            if ekey in seen_exact:
                stats["pruned_reasons"]["duplicate"] += 1
                continue
            expr_fields = _extract_fields(expr)
            if any((reg, fld) in corr_blacklist for fld in expr_fields):
                stats["pruned_reasons"]["corr_blacklist"] += 1
                continue
            lkey = (reg, delay, norm_expr)
            lint_ok = lint_cache.get(lkey)
            if lint_ok is None:
                lint_ok = bool(lint_fastexpr(expr, settings=st, consultant_mode=True).get("ok"))
                lint_cache[lkey] = lint_ok
            if not lint_ok:
                stats["pruned_reasons"]["unsafe_syntax"] += 1
                continue

            seen_exact.add(ekey)
            cleaned.append(item)

        if not cleaned:
            if not dry_run:
                _move_to_archive(af, archive_root, "exhausted")
            stats["archived_exhausted_files"] += 1
            continue

        active_kept += 1
        stats["candidates_after"] += len(cleaned)
        if len(cleaned) != len(items) and not dry_run:
            if is_dict:
                updated_obj = dict(raw)
                updated_obj["candidates"] = cleaned
                updated_obj["pruned_by_p407"] = len(items) - len(cleaned)
                payload_text = json.dumps(updated_obj, ensure_ascii=False, indent=2) + "\n"
            else:
                payload_text = json.dumps(cleaned, ensure_ascii=False, indent=2) + "\n"
            atomic_write_text(af, payload_text)

    stats["active_files_after"] = active_kept
    stats["pruned_reasons"] = dict(stats["pruned_reasons"])
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Archive exhausted/expired AI-tuned batches and prune locked/corr/tested candidates.")
    parser.add_argument("--repo", type=str, default=str(_REPO_ROOT))
    parser.add_argument("--keep-latest", type=int, default=8)
    parser.add_argument("--max-untested-hours", type=float, default=48.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    res = archive_and_prune_pool(
        Path(args.repo).resolve(),
        keep_latest=args.keep_latest,
        max_untested_hours=args.max_untested_hours,
        dry_run=args.dry_run,
    )
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
