#!/usr/bin/env python3
"""Thin backward-compatible shim delegating to scripts/kb_pipeline.py (SSOT).
Keeps `base_volume_1_file` and compiled symbols available for legacy tests/callers.
"""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.kb_pipeline import (  # noqa: F401
    KB_DIR,
    _is_clean_executable_formula,
    _walk_extract_brain,
    compile_kb,
    get_local_state_dir,
)


def main() -> int:
    compile_kb()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
