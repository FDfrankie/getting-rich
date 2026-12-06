#!/usr/bin/env python3
"""One-command SHA-256 verified installer & offline verifier for P107 Final Zero-Bug Convergence Bundle.

Usage (for AI agents or human operators):
    python -B scripts/apply_p107_final_patch.py
    python -B scripts/apply_p107_final_patch.py --dry-run
    python -B scripts/apply_p107_final_patch.py --skip-pytest
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
BUNDLE_ZIP = BASE_DIR / "scripts" / "p107_final_zero_bug_convergence_bundle.zip"
EXPECTED_SHA256 = "15e14b7e15174a4d567ea0d81eba0946aa42bff3ac112e8d82ba9848a770f9f0"
FORBIDDEN_TARGETS = {".env", "scripts/archive_zips/p39_golden_baseline_backup_20261123.zip"}


def verify_bundle() -> list[str]:
    if not BUNDLE_ZIP.exists():
        raise FileNotFoundError(f"Bundle not found: {BUNDLE_ZIP}")
    actual_sha = hashlib.sha256(BUNDLE_ZIP.read_bytes()).hexdigest()
    if actual_sha != EXPECTED_SHA256:
        raise ValueError(f"SHA-256 mismatch!\n  expected: {EXPECTED_SHA256}\n  actual:   {actual_sha}")
    with zipfile.ZipFile(BUNDLE_ZIP, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise ValueError(f"Corrupt member in zip: {bad}")
        names = zf.namelist()
    for n in names:
        if n in FORBIDDEN_TARGETS or n.startswith("/") or ".." in Path(n).parts:
            raise ValueError(f"Unsafe or forbidden target in bundle: {n}")
    return names


def extract_bundle(names: list[str], dry_run: bool = False) -> None:
    print(f"[P107] Verified SHA-256 ({EXPECTED_SHA256[:16]}...) | {len(names)} files")
    with zipfile.ZipFile(BUNDLE_ZIP, "r") as zf:
        for n in names:
            dst = BASE_DIR / n
            if dry_run:
                print(f"  [DRY-RUN] would write: {n}")
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(zf.read(n))
            print(f"  [WRITTEN] {n}")


def run_step(cmd: list[str], label: str) -> None:
    print(f"\n[P107] Running {label}: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(BASE_DIR), check=False)
    if proc.returncode != 0:
        raise SystemExit(f"[FAIL] {label} exited with code {proc.returncode}")
    print(f"[PASS] {label}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Apply and verify P107 Final Zero-Bug Convergence Bundle")
    parser.add_argument("--dry-run", action="store_true", help="Verify SHA-256 and list files without writing")
    parser.add_argument("--skip-pytest", action="store_true", help="Skip offline pytest suite after extraction")
    args = parser.parse_args()

    names = verify_bundle()
    extract_bundle(names, dry_run=args.dry_run)
    if args.dry_run:
        return 0

    py = sys.executable
    run_step([py, "-B", "scripts/generate_project_manifest.py"], "Regenerate PROJECT_MANIFEST.json")
    run_step([py, "-B", "scripts/generate_project_manifest.py", "--check"], "Strict Manifest LF/BOM Check")
    run_step(
        [
            py, "-B", "-m", "compileall", "-q",
            "quant_core", "crypto_trading", "taiwan_stock", "us_stock",
            "worldquant_brain", "web_ui", "data_persistence", "portfolio",
            "model_governance", "notifications", "observability", "scripts",
        ],
        "Bytecode Compileall Check",
    )
    if not args.skip_pytest:
        run_step(
            [
                py, "-B", "-m", "pytest", "tests",
                "-m", "not live and not brain_live and not binance_testnet_live and not bitunix_live and not e2e",
                "-q",
            ],
            "Offline Pytest Suite",
        )

    git_files = sorted(set(names + ["PROJECT_MANIFEST.json", "scripts/apply_p107_final_patch.py", "P107_FINAL_PATCH_INSTRUCTIONS_FOR_AI.md"]))
    print("\n=== P107 FINAL PATCH APPLIED & VERIFIED ===")
    print("Next explicit git add command (DO NOT use git add -A / git add .):")
    print("git add " + " ".join(git_files))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
