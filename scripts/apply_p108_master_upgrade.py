#!/usr/bin/env python3
"""P108 Master Convergence One-Click Verifier & Installer (SHA-256 verified, fail-closed)."""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path

EXPECTED_SHA256 = "ee454229df0c25e751bc924ad016be813739bfa5ed026db16a856af8a58bb62a"
FORBIDDEN_PATHS = frozenset({
    ".env",
    "scripts/archive_zips/p39_golden_baseline_backup_20261123.zip",
})


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify SHA-256 and apply P108 Master Convergence Bundle.")
    ap.add_argument("--dry-run", action="store_true", help="Verify SHA-256 and list files without writing.")
    ap.add_argument("--skip-tests", action="store_true", help="Skip offline pytest after extraction.")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    bundle = repo_root / "scripts" / "p108_master_convergence_bundle.zip"
    if not bundle.exists():
        print(f"[ERROR] Missing bundle: {bundle}", file=sys.stderr)
        return 2

    actual_sha = hashlib.sha256(bundle.read_bytes()).hexdigest()
    if actual_sha != EXPECTED_SHA256:
        print(f"[ERROR] SHA-256 mismatch! expected={EXPECTED_SHA256} actual={actual_sha}", file=sys.stderr)
        return 3
    print(f"[OK] SHA-256 verified: {actual_sha}")

    with zipfile.ZipFile(bundle, "r") as zf:
        names = sorted(zf.namelist())
        for n in names:
            if n in FORBIDDEN_PATHS or n.startswith("..") or n.startswith("/"):
                print(f"[ERROR] Forbidden path in bundle: {n}", file=sys.stderr)
                return 4
        print(f"[INFO] Bundle contains {len(names)} files:")
        for n in names:
            print(f"  - {n}")
        if args.dry_run:
            return 0
        for n in names:
            dst = repo_root / n
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(zf.read(n))

    print("[OK] All P108 files applied cleanly.")

    # Auto-remove root one-time pointer after successful apply to keep root clean for AI collaboration
    pointer = repo_root / "APPLY_P108_NOW_FOR_AI.md"
    if pointer.exists():
        pointer.unlink()
        print("[OK] Auto-cleaned root APPLY_P108_NOW_FOR_AI.md after successful apply.")

    # Regenerate PROJECT_MANIFEST.json
    gen_script = repo_root / "scripts" / "generate_project_manifest.py"
    if gen_script.exists():
        subprocess.run([sys.executable, "-B", str(gen_script)], cwd=str(repo_root), check=True)
        print("[OK] Regenerated PROJECT_MANIFEST.json.")

    # Compile-check core packages
    subprocess.run(
        [sys.executable, "-B", "-m", "compileall", "-q", "crypto_trading", "portfolio", "worldquant_brain", "web_ui", "notifications", "quant_core", "model_governance", "scripts"],
        cwd=str(repo_root),
        check=True,
    )
    print("[OK] compileall passed.")

    if not args.skip_tests:
        subprocess.run(
            [sys.executable, "-B", "-m", "pytest", "tests/test_p108_master_convergence.py", "tests/test_ai_governance_contract.py", "-q"],
            cwd=str(repo_root),
            check=True,
        )
        print("[OK] P108 offline tests passed.")

    print("\n[NEXT] Explicit git add command (NO git add -A):")
    print("git add " + " ".join(names) + " PROJECT_MANIFEST.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
