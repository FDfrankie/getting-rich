from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path
from typing import Any

MASTER_FILENAME = "ai_tuned_batch_master.json"
DEFAULT_DB_PATH = Path(r"C:\quant_envs\state\alpha_vault.db")


def _normalize_expr(expr: str) -> str:
    return " ".join(str(expr or "").strip().split())


def _safe_int(val: Any, default: int) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def _safe_float(val: Any, default: float) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _candidate_hash(
    region: str,
    expression: str,
    decay: int,
    neutralization: str,
    truncation: float,
) -> str:
    payload = (
        f"{region.upper()}|{_normalize_expr(expression)}|"
        f"{int(decay)}|{neutralization.upper()}|{round(float(truncation), 4)}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def _load_dispatched_hashes(db_path: Path) -> set[str]:
    if not db_path.exists():
        return set()
    try:
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=5.0)
        with closing(conn):
            rows = conn.execute("SELECT candidate_hash FROM ai_tuned_ingest_history").fetchall()
            return {str(r[0]) for r in rows if r and r[0]}
    except Exception:
        return set()


def _extract_items(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if isinstance(payload, dict) and isinstance(payload.get("candidates"), list):
        return [x for x in payload["candidates"] if isinstance(x, dict)]
    return []


def _atomic_write_json(path: Path, data: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".master_tmp_", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def consolidate_pool(
    root: Path,
    *,
    db_path: Path | None = None,
    apply_changes: bool = False,
) -> dict[str, Any]:
    pool_dir = root / "ai_tuned_alphas"
    if not pool_dir.exists():
        raise FileNotFoundError(f"Pool directory not found: {pool_dir}")

    archive_dir = pool_dir / "_archive"
    master_path = pool_dir / MASTER_FILENAME
    eff_db = db_path if db_path is not None else DEFAULT_DB_PATH
    dispatched_hashes = _load_dispatched_hashes(eff_db)

    scattered_files = sorted(pool_dir.glob("ai_tuned_batch_20*.json"), key=lambda p: p.name, reverse=True)
    all_files: list[Path] = []
    if master_path.is_file():
        all_files.append(master_path)
    all_files.extend(scattered_files)

    files_before = len(all_files)
    if not all_files:
        return {
            "mode": "apply" if apply_changes else "dry-run",
            "files_before": 0,
            "files_after": 0,
            "raw_items": 0,
            "skipped_dispatched": 0,
            "skipped_duplicate": 0,
            "kept_pending": 0,
            "archived_files": 0,
            "master_path": str(master_path),
        }

    seen_keys: set[tuple[str, str, int, int, str, float, str]] = set()
    kept: list[dict[str, Any]] = []
    raw_items = 0
    skipped_dispatched = 0
    skipped_duplicate = 0

    for bf in all_files:
        try:
            payload = json.loads(bf.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        for item in _extract_items(payload):
            raw_items += 1
            expr = str(item.get("expression") or "").strip()
            sett = item.get("settings") if isinstance(item.get("settings"), dict) else {}
            if not expr:
                continue
            reg = str(sett.get("region") or "USA").strip().upper() or "USA"
            uni = str(sett.get("universe") or "").strip().upper()
            dly = _safe_int(sett.get("delay"), 1)
            decay = _safe_int(sett.get("decay"), 4)
            neut = str(sett.get("neutralization") or "SUBINDUSTRY").strip().upper() or "SUBINDUSTRY"
            trunc = _safe_float(sett.get("truncation"), 0.08)

            chash = _candidate_hash(reg, expr, decay, neut, trunc)
            if chash in dispatched_hashes:
                skipped_dispatched += 1
                continue

            dedup_key = (reg, uni, dly, decay, neut, round(trunc, 4), _normalize_expr(expr))
            if dedup_key in seen_keys:
                skipped_duplicate += 1
                continue
            seen_keys.add(dedup_key)
            kept.append(item)

    archived_files = 0
    if apply_changes:
        _atomic_write_json(master_path, kept)
        for bf in scattered_files:
            archive_dir.mkdir(parents=True, exist_ok=True)
            dst = archive_dir / bf.name
            if dst.exists():
                dst.unlink()
            shutil.move(str(bf), str(dst))
            archived_files += 1

    files_after = 1 if (apply_changes or master_path.is_file()) else files_before
    if not apply_changes:
        files_after = files_before

    return {
        "mode": "apply" if apply_changes else "dry-run",
        "files_before": files_before,
        "files_after": files_after,
        "scattered_found": len(scattered_files),
        "raw_items": raw_items,
        "skipped_dispatched": skipped_dispatched,
        "skipped_duplicate": skipped_duplicate,
        "kept_pending": len(kept),
        "archived_files": archived_files,
        "master_path": str(master_path),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Idempotent rolling consolidator for ai_tuned_alphas.")
    parser.add_argument("--root", default=".", help="Repository root directory")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="Path to alpha_vault.db")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true", help="Preview consolidation without modifying files")
    group.add_argument("--apply", action="store_true", help="Write master file and archive scattered batches")
    args = parser.parse_args(argv)
    apply_flag = bool(args.apply) and not bool(args.dry_run)
    summary = consolidate_pool(
        Path(args.root).resolve(),
        db_path=Path(args.db),
        apply_changes=apply_flag,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
