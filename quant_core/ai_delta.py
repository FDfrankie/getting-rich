from __future__ import annotations
import logging
_logger = logging.getLogger(__name__)

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

from quant_core.io_utils import atomic_write_text

_ROW_RE = re.compile(r"^\|\s*(P\d+|[^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*(.+?)\s*\|$")


_P667_AI_DELTA_HARDENING = True


def _clean_cell(val: str) -> str:
    return " ".join(str(val or "").replace("|", "/").strip().split())


def _safe_max_entries(val: object, default: int = 10) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        fv = float(val)
    except (TypeError, ValueError, OverflowError):
        return default
    if not math.isfinite(fv):
        return default
    return max(1, min(100, int(fv)))


def append_ai_delta(
    repo_root: Path,
    *,
    patch_id: str,
    scope: str,
    summary: str,
    max_entries: int = 10,
    date_utc: str | None = None,
) -> Path:
    root = Path(repo_root)
    delta_path = root / "docs" / "AI_DELTA.md"
    reg_path = root / "PATCH_REGISTRY.json"

    head_patch = patch_id
    next_id = ""
    active_brain = ""
    active_crypto = ""
    if reg_path.is_file():
        try:
            reg = json.loads(reg_path.read_text(encoding="utf-8-sig", errors="replace"))
            if isinstance(reg, dict):
                head_patch = str(reg.get("head_applied_patch") or head_patch).strip() or head_patch
                raw_next = str(reg.get("next_patch_id") or "").strip()
                next_id = raw_next[1:] if raw_next.upper().startswith("P") else raw_next
                akb = reg.get("active_kb") if isinstance(reg.get("active_kb"), dict) else {}
                active_brain = Path(str(akb.get("brain") or "")).name
                active_crypto = Path(str(akb.get("crypto") or "")).name
        except Exception as _srm_exc:
            _logger.debug("Suppressed %s at ai_delta.py:%d: %s", type(_srm_exc).__name__, 44, _srm_exc)

    existing_rows: list[tuple[str, str, str, str]] = []
    if delta_path.is_file():
        try:
            raw_delta_text = delta_path.read_text(encoding="utf-8-sig", errors="replace")
        except OSError as _delta_exc:
            _logger.debug("ai_delta existing read skipped: %s", _delta_exc)
            raw_delta_text = ""
        for raw_line in raw_delta_text.splitlines():
            line = raw_line.strip()
            if not line.startswith("|") or line.startswith("| ID ") or line.startswith("| :---"):
                continue
            m = _ROW_RE.match(line)
            if m:
                existing_rows.append((m.group(1).strip(), m.group(2).strip(), m.group(3).strip(), m.group(4).strip()))

    pid_clean = _clean_cell(patch_id)
    if not pid_clean:
        raise ValueError("patch_id must be non-empty")
    dt_clean = _clean_cell(date_utc or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%MZ"))
    scope_clean = _clean_cell(scope)
    sum_clean = _clean_cell(summary)

    merged: list[tuple[str, str, str, str]] = [(pid_clean, dt_clean, scope_clean, sum_clean)]
    pid_upper = pid_clean.upper()
    for row in existing_rows:
        if row[0].upper() != pid_upper:
            merged.append(row)
    safe_max = _safe_max_entries(max_entries, 10)
    kept = merged[:safe_max]

    meta_parts = [f"head={head_patch}"]
    if next_id:
        meta_parts.append(f"next=P{next_id}")
    if active_brain:
        meta_parts.append(f"brain_kb={active_brain}")
    if active_crypto:
        meta_parts.append(f"crypto_kb={active_crypto}")

    lines = [
        "MANDATORY FIRST READ: AGENTS.md | docs/AI_DELTA.md | docs/QUANT_OPS_RUNBOOK.md",
        "",
        "# Antigravity Quant — Rolling AI Delta Feed (Last 10 Updates)",
        "",
        f"> **Token-Saver SSOT** ({' | '.join(meta_parts)}): Auto-maintained rolling changelog. Read this + `AGENTS.md` first instead of scanning git history.",
        "",
        "| ID | UTC | Scope | Change & Active Rule |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for r_id, r_dt, r_sc, r_sum in kept:
        lines.append(f"| {r_id} | {r_dt} | {r_sc} | {r_sum} |")
    lines.append("")
    return atomic_write_text(delta_path, "\n".join(lines), encoding="utf-8", normalize_lf=True)
