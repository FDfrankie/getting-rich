from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

SURVEY_SYNC_VERSION = "P371"
_KB_VER_RE = re.compile(r"worldquant_brain_official_kb_v(\d+).*\.json\.gz$", re.IGNORECASE)
_OBSOLETE_BAK_RE = re.compile(r"^obsolete_.*\.bak$", re.IGNORECASE)


def _write_text_atomic(path: Path, text: str) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        try:
            if path.read_text(encoding="utf-8") == text:
                return False
        except OSError:
            pass
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)
    return True


def sync_survey_summary(proj_root: Path, summary_payload: dict[str, Any]) -> tuple[Path, bool]:
    target = proj_root / "data_persistence" / "survey_consolidated_meta.json"
    text = json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n"
    changed = _write_text_atomic(target, text)
    return target, changed


def cleanup_obsolete_snapshots(proj_root: Path) -> dict[str, Any]:
    removed: list[str] = []
    preserved: list[str] = []

    staging_dir = proj_root / "_staging"
    if staging_dir.is_dir():
        for item in sorted(staging_dir.iterdir()):
            if item.is_file() and _OBSOLETE_BAK_RE.match(item.name):
                try:
                    item.unlink()
                    removed.append(str(item.relative_to(proj_root)).replace("\\", "/"))
                except OSError:
                    pass

    kb_dir = proj_root / "BRAIN_官方知識庫與研究紀錄"
    if kb_dir.is_dir():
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
                    except OSError:
                        pass
                else:
                    preserved.append(path.name)

    return {"removed": removed, "preserved": sorted(set(preserved))}
