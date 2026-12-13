#!/usr/bin/env python3
"""Thin backward-compatible shim delegating to scripts/kb_pipeline.py (SSOT)."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.kb_pipeline import get_local_state_dir, index_all_project_data  # noqa: F401


def main() -> int:
    index_all_project_data()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
