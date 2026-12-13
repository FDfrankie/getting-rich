#!/usr/bin/env python3
"""Thin backward-compatible shim delegating to scripts/line_ops_cli.py (SSOT)."""
from __future__ import annotations

from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from scripts.line_ops_cli import (  # noqa: F401
    extract_trycloudflare_url,
    resolve_cloudflared_bin,
    run_tunnel as main,
    sync_line_webhook_endpoint,
)

if __name__ == "__main__":
    raise SystemExit(main())
