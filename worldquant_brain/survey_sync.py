from __future__ import annotations

import logging
_logger = logging.getLogger(__name__)
import gzip
import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any

SURVEY_SYNC_VERSION = "P405"
_KB_VER_RE = re.compile(r"worldquant_brain_official_kb_v(\d+).*\.json\.gz$", re.IGNORECASE)
_SURVEY_DUP_RE = re.compile(r"^survey_consolidated_latest\s+\((\d+)\)\.json\.gz$", re.IGNORECASE)
_TMP_XLSX_RE = re.compile(r".*\.tmp\.xlsx$", re.IGNORECASE)
_OBSOLETE_BAK_RE = re.compile(r"^obsolete_.*\.bak$", re.IGNORECASE)


def consolidate_drive_survey_duplicates(kb_dir: Path) -> list[str]:
    removed: list[str] = []
    if not kb_dir.is_dir():
        return removed
    primary = kb_dir / "survey_consolidated_latest.json.gz"
    candidates: list[tuple[float, int, Path]] = []
    if primary.exists() and primary.is_file():
        candidates.append((primary.stat().st_mtime, 0, primary))
    for item in sorted(kb_dir.iterdir()):
        if not item.is_file():
            continue
        m_dup = _SURVEY_DUP_RE.match(item.name)
        if m_dup:
            candidates.append((item.stat().st_mtime, int(m_dup.group(1)), item))
        elif _TMP_XLSX_RE.match(item.name) and item.stat().st_size == 0:
            try:
                item.unlink()
                removed.append(item.name)
            except OSError as _silent_exc:
                _logger.debug("Suppressed %s at survey_sync.py:37: %s", type(_silent_exc).__name__, _silent_exc)
    valid_cands: list[tuple[float, int, Path]] = []
    for mt, num, path in candidates:
        try:
            with gzip.open(path, "rb") as gz:
                raw = gz.read()
            json.loads(raw.decode("utf-8"))
            valid_cands.append((mt, num, path))
        except Exception:
            if path != primary:
                try:
                    path.unlink()
                    removed.append(path.name)
                except OSError as _silent_exc:
                    _logger.debug("Suppressed %s at survey_sync.py:51: %s", type(_silent_exc).__name__, _silent_exc)
    if valid_cands:
        valid_cands.sort(key=lambda x: (x[0], x[1], x[2].stat().st_size), reverse=True)
        winner = valid_cands[0][2]
        if winner != primary:
            tmp = primary.with_name(f".{primary.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
            try:
                tmp.write_bytes(winner.read_bytes())
                for attempt in range(5):
                    try:
                        os.replace(tmp, primary)
                        break
                    except PermissionError:
                        if attempt >= 4:
                            raise
                        time.sleep(0.05 * (2 ** attempt))
            finally:
                if tmp.exists():
                    try:
                        tmp.unlink()
                    except OSError as _silent_exc:
                        _logger.debug("Suppressed %s at survey_sync.py:72: %s", type(_silent_exc).__name__, _silent_exc)
            if winner.exists():
                try:
                    winner.unlink()
                    removed.append(winner.name)
                except OSError as _silent_exc:
                    _logger.debug("Suppressed %s at survey_sync.py:78: %s", type(_silent_exc).__name__, _silent_exc)
        for _, _, path in valid_cands[1:]:
            if path != primary and path.exists():
                try:
                    path.unlink()
                    removed.append(path.name)
                except OSError as _silent_exc:
                    _logger.debug("Suppressed %s at survey_sync.py:85: %s", type(_silent_exc).__name__, _silent_exc)
    return removed


def _write_text_atomic(path: Path, text: str) -> bool:
    _p387_atomic_marker = "P387_SURVEY_SYNC_UNIQUE_TMP_AND_RETRY_GUARD"
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        try:
            if target.read_text(encoding="utf-8") == text:
                return False
        except OSError as _silent_exc:
            _logger.debug("Suppressed %s at survey_sync.py:98: %s", type(_silent_exc).__name__, _silent_exc)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8", newline="\n")
        for attempt in range(5):
            try:
                os.replace(tmp, target)
                break
            except PermissionError:
                if attempt >= 4:
                    raise
                time.sleep(0.05 * (2 ** attempt))
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError as _silent_exc:
                _logger.debug("Suppressed %s at survey_sync.py:115: %s", type(_silent_exc).__name__, _silent_exc)
    return True


def sync_survey_summary(proj_root: Path | str, summary_payload: dict[str, Any] | None) -> tuple[Path, bool]:
    _p387_sync_marker = "P387_SURVEY_SYNC_PATH_AND_PAYLOAD_GUARD"
    root = Path(proj_root)
    payload = summary_payload if isinstance(summary_payload, dict) else {}
    target = root / "data_persistence" / "survey_consolidated_meta.json"
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    changed = _write_text_atomic(target, text)
    return target, changed


def cleanup_obsolete_snapshots(proj_root: Path | str) -> dict[str, Any]:
    _p387_clean_marker = "P387_SURVEY_SYNC_CLEANUP_PATH_GUARD"
    proj_root = Path(proj_root)
    removed: list[str] = []
    preserved: list[str] = []

    staging_dir = proj_root / "_staging"
    if staging_dir.is_dir():
        for item in sorted(staging_dir.iterdir()):
            if item.is_file() and _OBSOLETE_BAK_RE.match(item.name):
                try:
                    item.unlink()
                    removed.append(str(item.relative_to(proj_root)).replace("\\", "/"))
                except OSError as _silent_exc:
                    _logger.debug("Suppressed %s at survey_sync.py:143: %s", type(_silent_exc).__name__, _silent_exc)

    kb_dir = proj_root / "BRAIN_官方知識庫與研究紀錄"
    if kb_dir.is_dir():
        for rel_dup in consolidate_drive_survey_duplicates(kb_dir):
            removed.append(f"BRAIN_官方知識庫與研究紀錄/{rel_dup}")
        kb_versions: list[tuple[int, Path]] = []
        for item in sorted(kb_dir.iterdir()):
            if not item.is_file():
                continue
            low = item.name.lower()
            if low.endswith(".db") or ".sqlite" in low or low == ".env":
                preserved.append(item.name)
                continue
            if low == "survey_consolidated_latest.json.gz":
                preserved.append(item.name)
                continue
            m = _KB_VER_RE.match(item.name)
            if m:
                kb_versions.append((int(m.group(1)), item))
        if kb_versions:
            max_ver = max(ver for ver, _ in kb_versions)
            for ver, path in kb_versions:
                if ver < max_ver:
                    try:
                        path.unlink()
                        removed.append(str(path.relative_to(proj_root)).replace("\\", "/"))
                    except OSError as _silent_exc:
                        _logger.debug("Suppressed %s at survey_sync.py:171: %s", type(_silent_exc).__name__, _silent_exc)
                else:
                    preserved.append(path.name)

    return {"removed": removed, "preserved": sorted(set(preserved))}
