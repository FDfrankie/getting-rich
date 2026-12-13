#!/usr/bin/env python3
"""Thin backward-compatible shim delegating to scripts/kb_pipeline.py (SSOT)."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.kb_pipeline import (  # noqa: F401
    VALID_KBS,
    get_index_stats,
    get_local_index_path,
    list_kb_sections,
    query_main as main,
    search_kb,
)

if __name__ == "__main__":
    raise SystemExit(main())
