#!/usr/bin/env python3
"""
Antigravity Quant — Live Bundle & AI-Readiness Verification Gate (P127)
=======================================================================
Replaces obsolete `BUNDLE_MANIFEST.json` / `reports/` checks with live
verification of `PATCH_REGISTRY.json`, `PROJECT_MANIFEST.json`,
`docs/AI_QUANT_HOT_INDEX.md`, and 5-namespace KB readiness.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def verify_readiness(root: Path | None = None) -> dict[str, object]:
    base = root or ROOT
    checks: dict[str, bool] = {}
    errors: list[str] = []

    required = [
        "AGENTS.md",
        "CLAUDE.md",
        "GEMINI.md",
        "PATCH_REGISTRY.json",
        "PROJECT_MANIFEST.json",
        "docs/AI_ALPHA_YIELD_AND_TUNING_PLAYBOOK.md",
        "docs/AI_HOURLY_AUDIT_AND_PATCH_PROTOCOL.md",
        "docs/AI_QUANT_HOT_INDEX.md",
        "docs/AI_SURVEY_AND_LIFECYCLE_REGISTRY.md",
        "data_persistence/kb_catalog_summary.json",
        "data_persistence/kb_runtime_seeds.json",
        "data_persistence/crypto_kb_runtime_rules.json",
        "scripts/compile_kb_for_ai_and_runtime.py",
        "scripts/index_all_project_data.py",
        "scripts/query_kb_index.py",
    ]
    for rel in required:
        ok = (base / rel).exists()
        checks[rel] = ok
        if not ok:
            errors.append(f"MISSING:{rel}")

    # Validate BOM-free UTF-8 JSONs
    for jrel in ("PATCH_REGISTRY.json", "PROJECT_MANIFEST.json", "data_persistence/kb_catalog_summary.json"):
        p = base / jrel
        if p.exists():
            raw = p.read_bytes()
            if raw.startswith(b"\xef\xbb\xbf"):
                errors.append(f"BOM_DETECTED:{jrel}")
            try:
                json.loads(raw.decode("utf-8"))
            except Exception as exc:
                errors.append(f"INVALID_JSON:{jrel}:{exc}")

    # Ensure no leftover one-off apply_p*.py in scripts/
    scripts_dir = base / "scripts"
    if scripts_dir.exists():
        stray = sorted(p.name for p in scripts_dir.glob("apply_p*.py"))
        if stray:
            errors.append(f"STRAY_APPLIERS_IN_SCRIPTS:{','.join(stray)}")

    status = "READY" if not errors else "BLOCKED"
    return {"status": status, "checks_passed": sum(checks.values()), "checks_total": len(checks), "errors": errors}


def main() -> int:
    res = verify_readiness()
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res["status"] == "READY" else 1


if __name__ == "__main__":
    sys.exit(main())
