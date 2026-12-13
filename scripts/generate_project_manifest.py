#!/usr/bin/env python3
"""Deterministic generator and strict byte/LF CI checker for PROJECT_MANIFEST.json (v2)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from quant_core.io_utils import atomic_write_bytes

MANIFEST_PATH = BASE_DIR / "PROJECT_MANIFEST.json"
CORE_PACKAGES = [
    "worldquant_brain",
    "crypto_trading",
    "portfolio",
    "quant_core",
    "taiwan_stock",
    "us_stock",
    "model_governance",
    "data_persistence",
    "web_ui",
    "observability",
    "notifications",
    "scripts",
]


def _resolve_regions() -> tuple[list[str], list[str]]:
    default_unlocked = ["USA", "JPN", "AMR", "GBR", "EUR", "DEU", "ASI", "IND", "GLB", "CHN"]
    default_locked = ["HKG", "KOR", "TWN"]
    try:
        from worldquant_brain.consultant_rules import GRAND_MASTER_LOCKED_REGIONS
        locked = sorted(str(r) for r in GRAND_MASTER_LOCKED_REGIONS) or default_locked
    except Exception:
        locked = default_locked
    try:
        from worldquant_brain.consultant_rules import GOLD_UNLOCKED_REGIONS_10
        unlocked = [str(r) for r in GOLD_UNLOCKED_REGIONS_10] or default_unlocked
    except Exception:
        unlocked = default_unlocked
    return unlocked, locked


def _count_py_files(pkg_dir: Path) -> int:
    if not pkg_dir.exists():
        return 0
    return sum(1 for p in pkg_dir.rglob("*.py") if "__pycache__" not in p.parts)


def build_manifest(base_dir: Path = BASE_DIR) -> dict:
    unlocked, locked = _resolve_regions()
    pkg_counts = {pkg: _count_py_files(base_dir / pkg) for pkg in CORE_PACKAGES}
    return {
        "schema_version": 2,
        "project": "antigravity-quant",
        "brain_tier": "CONSULTANT_GOLD",
        "unlocked_regions": unlocked,
        "campaign_unlocked_regions": locked,
        "live_unlocked_regions": sorted(set(unlocked) | set(locked)),
        "locked_regions": [],
        "runtime_switches": {
            "brain_max_concurrent_sims": 8,
            "brain_multi_sim_batch_size": 10,
            "brain_max_daily_signins": 4,
            "brain_min_signin_gap_sec": 900,
            "brain_auto_submit_default": "respect_env",
            "crypto_settlement_currency": "USDT",
            "crypto_pyramider_enabled": True,
        },
        "package_py_counts": pkg_counts,
    }


def render_manifest_bytes(base_dir: Path = BASE_DIR) -> bytes:
    return (json.dumps(build_manifest(base_dir), indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate or strictly verify PROJECT_MANIFEST.json v2")
    parser.add_argument("--check", action="store_true", help="Strict byte-for-byte LF & BOM-free verification")
    args = parser.parse_args()
    expected_bytes = render_manifest_bytes(BASE_DIR)

    if args.check:
        if not MANIFEST_PATH.exists():
            print("PROJECT_MANIFEST.json missing", file=sys.stderr)
            return 1
        actual_bytes = MANIFEST_PATH.read_bytes()
        if actual_bytes.startswith(b"\xef\xbb\xbf"):
            print("PROJECT_MANIFEST.json contains UTF-8 BOM", file=sys.stderr)
            return 1
        if b"\r" in actual_bytes:
            print("PROJECT_MANIFEST.json contains CR/CRLF; LF-only is required", file=sys.stderr)
            return 1
        if actual_bytes != expected_bytes:
            print("PROJECT_MANIFEST.json is out of date; run: python -B scripts/generate_project_manifest.py", file=sys.stderr)
            return 1
        print("PROJECT_MANIFEST.json OK (strict LF, BOM-free, byte-exact)")
        return 0

    atomic_write_bytes(MANIFEST_PATH, expected_bytes)
    print(f"Wrote {MANIFEST_PATH} ({len(expected_bytes)} bytes, LF)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
