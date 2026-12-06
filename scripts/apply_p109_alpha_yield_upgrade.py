#!/usr/bin/env python3
"""P109 Alpha Yield & 24/7 Uptime Accelerator One-Click Installer (apply after P108)."""
from __future__ import annotations

import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path

EXPECTED_SHA256 = "a2e9d8251bbacdf99c27d17c4a342058133597190f315c045087ddf27c327d2b"


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    bundle = repo_root / "scripts" / "p109_alpha_yield_accelerator_bundle.zip"
    if not bundle.exists():
        print(f"[ERROR] Missing bundle: {bundle}", file=sys.stderr)
        return 2
    actual = hashlib.sha256(bundle.read_bytes()).hexdigest()
    if actual != EXPECTED_SHA256:
        print(f"[ERROR] SHA-256 mismatch! expected={EXPECTED_SHA256} actual={actual}", file=sys.stderr)
        return 3
    with zipfile.ZipFile(bundle, "r") as zf:
        names = sorted(zf.namelist())
        for n in names:
            dst = repo_root / n
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(zf.read(n))
    print(f"[OK] Applied P109 ({len(names)} files), SHA-256 verified.")
    subprocess.run([sys.executable, "-B", "-m", "compileall", "-q", "worldquant_brain", "scripts"], cwd=str(repo_root), check=True)
    subprocess.run([sys.executable, "-B", "-m", "pytest", "tests/test_p109_alpha_yield_accelerator.py", "-q"], cwd=str(repo_root), check=True)
    print("git add " + " ".join(names))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
