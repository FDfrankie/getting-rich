#!/usr/bin/env python3
"""Deterministic generator and CI checker for PROJECT_MANIFEST.json (v2, LF-enforced)."""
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
    "scripts",
]


def _resolve_regions() -> tuple[list[str], list[str]]:
    default_unlocked = ["USA", "JPN", "AMR", "GBR", "EUR", "DEU", "ASI", "IND", "GLB", "CHN"]
    default_locked = ["KOR", "TWN", "HKG"]
    try:
        from worldquant_brain.consultant_rules import GRAND_MASTER_LOCKED_REGIONS
        locked = sorted(str(r) for r in GRAND_MASTER_LOCKED_REGIONS) or default_locked
    except Exception:
        locked = default_locked
    return default_unlocked, locked


def build_manifest(base_dir: Path = BASE_DIR) -> dict:
    unlocked, locked = _resolve_regions()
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
            "brain_max_concurrent_sims": 8,
            "brain_multi_sim_batch_size": 10,
            "brain_max_daily_signins": 4,
            "brain_min_signin_gap_sec": 900,
            "brain_auto_submit_default": False,
            "crypto_settlement_currency": "USDT",
            "crypto_pyramider_enabled": True,
        },
        "package_py_counts": pkg_counts,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate or verify PROJECT_MANIFEST.json v2")
    parser.add_argument("--check", action="store_true", help="Verify manifest matches generated output")
    args = parser.parse_args()
    data = build_manifest(BASE_DIR)
    rendered = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    if args.check:
        if not MANIFEST_PATH.exists():
            print("PROJECT_MANIFEST.json missing", file=sys.stderr)
            return 1
        existing = MANIFEST_PATH.read_text(encoding="utf-8").replace("\r\n", "\n")
        if existing != rendered:
            print("PROJECT_MANIFEST.json is out of date; run python -B scripts/generate_project_manifest.py", file=sys.stderr)
            return 1
        print("PROJECT_MANIFEST.json OK")
        return 0
    with open(MANIFEST_PATH, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(rendered)
    print(f"Wrote {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
