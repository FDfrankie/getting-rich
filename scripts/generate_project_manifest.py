#!/usr/bin/env python3
"""Deterministic generator and CI checker for PROJECT_MANIFEST.json (v2)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MANIFEST_PATH = BASE_DIR / "PROJECT_MANIFEST.json"

CORE_PACKAGES = [
    "worldquant_brain",
    "crypto_trading",
    "portfolio",
    "quant_core",
    "data_persistence",
    "web_ui",
    "observability",
    "notifications",
    "scripts",
]


def build_manifest(base_dir: Path = BASE_DIR) -> dict:
    pkg_counts = {}
    for pkg in CORE_PACKAGES:
        d = base_dir / pkg
        pkg_counts[pkg] = len(list(d.rglob("*.py"))) if d.exists() else 0
    return {
        "schema_version": 2,
        "project": "antigravity-quant",
        "brain_tier": "CONSULTANT_GOLD",
        "unlocked_regions": ["USA", "JPN", "AMR", "GBR", "EUR", "DEU", "ASI", "IND", "GLB", "CHN"],
        "locked_regions": ["KOR", "TWN", "HKG"],
        "runtime_switches": {
            "brain_max_concurrent_sims": 8,
            "brain_multi_sim_batch_size": 10,
            "brain_max_daily_signins": 4,
            "brain_min_signin_gap_sec": 900,
            "brain_auto_submit_default": False,
            "crypto_settlement_currency": "USDT",
        },
        "package_py_counts": pkg_counts,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate or verify PROJECT_MANIFEST.json v2")
    parser.add_argument("--check", action="store_true", help="Verify manifest matches generated output")
    args = parser.parse_args()
    data = build_manifest(BASE_DIR)
    rendered = json.dumps(data, indent=2, ensure_ascii=False) + chr(10)
    if args.check:
        if not MANIFEST_PATH.exists():
            print("PROJECT_MANIFEST.json missing", file=sys.stderr)
            return 1
        existing = MANIFEST_PATH.read_text(encoding="utf-8")
        if existing != rendered:
            print("PROJECT_MANIFEST.json is out of date; run python -B scripts/generate_project_manifest.py", file=sys.stderr)
            return 1
        print("PROJECT_MANIFEST.json OK")
        return 0
    MANIFEST_PATH.write_text(rendered, encoding="utf-8")
    print(f"Wrote {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
