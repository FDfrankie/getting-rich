#!/usr/bin/env python3
"""Deterministic generator and strict byte-level CI checker for PROJECT_MANIFEST.json (v2, LF/no-BOM)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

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
    "model_governance",
    "taiwan_stock",
    "us_stock",
    "scripts",
]


def _resolve_consultant_truth() -> tuple[list[str], list[str], int, int]:
    from worldquant_brain.consultant_rules import (
        CONSULTANT_PAYOUT_LIMITS,
        GOLD_CONSULTANT_REGIONS,
        GRAND_MASTER_ONLY_REGIONS,
    )

    unlocked = [str(r) for r in GOLD_CONSULTANT_REGIONS]
    locked = sorted(str(r) for r in GRAND_MASTER_ONLY_REGIONS)
    max_concurrent = int(CONSULTANT_PAYOUT_LIMITS.get("max_concurrent_sims", 8))
    regular_per_day = int(CONSULTANT_PAYOUT_LIMITS.get("regular_per_day", 4))
    return unlocked, locked, max_concurrent, regular_per_day


def build_manifest(base_dir: Path = BASE_DIR) -> dict:
    unlocked, locked, max_concurrent, regular_per_day = _resolve_consultant_truth()
    pkg_counts = {
        pkg: (len(list((base_dir / pkg).rglob("*.py"))) if (base_dir / pkg).exists() else 0)
        for pkg in CORE_PACKAGES
    }
    return {
        "schema_version": 2,
        "project": "antigravity-quant",
        "brain_tier": "CONSULTANT_GOLD",
        "unlocked_regions": unlocked,
        "locked_regions": locked,
        "runtime_switches": {
            "brain_max_concurrent_sims": max_concurrent,
            "brain_multi_sim_batch_size": 10,
            "brain_max_daily_submissions": regular_per_day,
            "brain_max_daily_signins": 4,
            "brain_min_signin_gap_sec": 900,
            "brain_auto_submit_default": False,
            "crypto_settlement_currency": "USDT",
            "crypto_pyramider_enabled": True,
        },
        "package_py_counts": pkg_counts,
    }


def check_manifest_bytes(manifest_path: Path = MANIFEST_PATH, base_dir: Path = BASE_DIR) -> tuple[bool, str]:
    if not manifest_path.exists():
        return False, "PROJECT_MANIFEST.json missing"
    raw = manifest_path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        return False, "PROJECT_MANIFEST.json contains UTF-8 BOM"
    if b"\r\n" in raw or b"\r" in raw:
        return False, "PROJECT_MANIFEST.json contains CRLF/CR line endings (must be pure LF)"
    expected = (json.dumps(build_manifest(base_dir), indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    if raw != expected:
        return False, "PROJECT_MANIFEST.json byte mismatch; run python -B scripts/generate_project_manifest.py"
    return True, "PROJECT_MANIFEST.json OK"


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate or verify PROJECT_MANIFEST.json v2")
    parser.add_argument("--check", action="store_true", help="Verify manifest matches generated output byte-for-byte")
    args = parser.parse_args()
    if args.check:
        ok, msg = check_manifest_bytes(MANIFEST_PATH, BASE_DIR)
        if not ok:
            print(msg, file=sys.stderr)
            return 1
        print(msg)
        return 0
    data = build_manifest(BASE_DIR)
    rendered = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    MANIFEST_PATH.write_bytes(rendered.encode("utf-8"))
    print(f"Wrote {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
