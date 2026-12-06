"""Import verified 2026-11-25 WorldQuant BRAIN passed Unsubmitted & Submitted backup JSON into alpha_vault.db.

Strictly read-only against WorldQuant BRAIN (NEVER submits any alpha).
Idempotently archives all 138 verified 0-FAIL Unsubmitted Alphas + 4 ACTIVE Submitted Alphas
into `qualified_alpha_archive` inside `C:\\quant_envs\\state\\alpha_vault.db` and exports
an updated `qualified_alpha_formulas_vault.json`.

Usage:
    python scripts/import_backup_to_alpha_vault.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from worldquant_brain.brain_client import BrainClient


def main() -> int:
    backup_json = ROOT / "BRAIN_官方知識庫與研究紀錄" / "worldquant_brain_unsubmitted_passed_full_backup_2026_11_25.json"
    if not backup_json.exists():
        print(f"[ERROR] Backup JSON not found: {backup_json}")
        return 1

    payload = json.loads(backup_json.read_text(encoding="utf-8"))
    client = BrainClient()

    imported_unsub = 0
    imported_sub = 0

    for bucket_key in ("consultant_reserve", "bronze_submittable_worst_first"):
        for r in payload.get(bucket_key, []):
            sett = {
                "region": r.get("region", "USA"),
                "universe": r.get("universe", "TOP3000"),
                "delay": int(r.get("delay", 1) or 1),
                "neutralization": str(r.get("neutralization", "SUBINDUSTRY")).upper(),
                "decay": int(r.get("decay", 0) or 0),
                "truncation": float(r.get("truncation", 0.08) or 0.08),
            }
            client.archive_qualified_alpha(
                alpha_id=str(r["alpha_id"]),
                expression=str(r["expression"]),
                sharpe=float(r["sharpe"]),
                fitness=float(r["fitness"]),
                turnover=float(r["turnover"]),
                margin=float(r.get("margin") or 0.0),
                settings=sett,
                returns=float(r.get("returns") or 0.0),
                drawdown=float(r.get("drawdown") or 0.0),
                sub_universe_sharpe=float(r["sub_universe_sharpe"]) if r.get("sub_universe_sharpe") is not None else None,
                submit_status=None,
                source="BROWSER_VERIFIED_0FAIL_BACKUP_20261125",
            )
            imported_unsub += 1

    for r in payload.get("submitted_active", []):
        sett = {
            "region": r.get("region", "USA"),
            "universe": r.get("universe", "TOP3000"),
            "delay": int(r.get("delay", 1) or 1),
            "neutralization": str(r.get("neutralization", "SUBINDUSTRY")).upper(),
            "decay": int(r.get("decay", 4) or 4),
            "truncation": float(r.get("truncation", 0.08) or 0.08),
        }
        client.archive_qualified_alpha(
            alpha_id=str(r["alpha_id"]),
            expression=str(r["expression"]),
            sharpe=float(r["sharpe"]),
            fitness=float(r["fitness"]),
            turnover=float(r["turnover"]),
            margin=float(r.get("margin") or 0.0),
            settings=sett,
            returns=float(r.get("returns") or 0.0),
            drawdown=float(r.get("drawdown") or 0.0),
            submit_status="SUBMITTED",
            source="BROWSER_VERIFIED_ACTIVE_20261125",
        )
        imported_sub += 1

    vault_out = ROOT / "observability" / "qualified_alpha_formulas_vault.json"
    if not vault_out.parent.exists():
        vault_out = ROOT / "qualified_alpha_formulas_vault.json"
    exported = client.export_qualified_formula_vault(output_path=vault_out)
    print(json.dumps({
        "ok": True,
        "imported_unsubmitted_0fail": imported_unsub,
        "imported_submitted_active": imported_sub,
        "vault_summary": exported.get("summary"),
        "vault_json_path": str(vault_out),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
