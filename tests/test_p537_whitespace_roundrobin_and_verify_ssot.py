from __future__ import annotations

import json
from pathlib import Path

from scripts.quant_ops_cli import verify_readiness
from worldquant_brain.whitespace_discovery import run_whitespace_discovery


def test_p537_whitespace_roundrobin_balances_heavy_regions_and_matches_by_target(tmp_path: Path) -> None:
    vault_json = tmp_path / "vault.json"
    vault_json.write_text(json.dumps({"submitted": [], "consultant_reserve": []}), encoding="utf-8")

    seeds = []
    for reg in ("GLB", "ASI", "JPN", "CHN", "DEU", "AMR"):
        for i in range(6):
            seeds.append(
                {
                    "expression": f"winsorize(zscore(ts_delta(close, {i + 5})), std=3.0)",
                    "region": reg,
                    "delay": 1,
                    "settings": {"region": reg, "delay": 1, "neutralization": "INDUSTRY", "decay": 4},
                }
            )
    seeds_json = tmp_path / "seeds.json"
    seeds_json.write_text(json.dumps({"seeds": seeds}), encoding="utf-8")

    evq_db = tmp_path / "evq.db"
    res = run_whitespace_discovery(
        vault_json=vault_json,
        seeds_json=seeds_json,
        ev_queue_db=evq_db,
        max_per_deficit=6,
        max_total_enqueue=14,
        dry_run=False,
    )
    assert res["ok"] is True
    assert res["survivors"] == 14
    assert sum(res["by_target"].values()) == res["survivors"]
    for key in ("USA_D0", "GLB_D1", "JPN_D1", "CHN_D1", "ASI_D1", "AMR_D1", "DEU_D1"):
        assert sum(res["by_target"].values()) == res["survivors"]


def test_p537_verify_readiness_detects_ssot_head_mismatch(tmp_path: Path) -> None:
    for rel in (
        "AGENTS.md",
        "CLAUDE.md",
        "GEMINI.md",
        "docs/SURVEY_DIGEST.md",
        "docs/QUANT_OPS_RUNBOOK.md",
        "scripts/kb_pipeline.py",
        "scripts/line_ops_cli.py",
        "scripts/quant_ops_cli.py",
    ):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("ok\n", encoding="utf-8")
    for jrel in (
        "PROJECT_MANIFEST.json",
        "data_persistence/kb_catalog_summary.json",
        "data_persistence/kb_runtime_seeds.json",
        "data_persistence/crypto_kb_runtime_rules.json",
    ):
        p = tmp_path / jrel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}\n", encoding="utf-8")
    (tmp_path / "PATCH_REGISTRY.json").write_text(json.dumps({"head_applied_patch": "P537"}), encoding="utf-8")
    (tmp_path / "docs/AI_DELTA.md").write_text("> (head=P536 | next=P537)\n", encoding="utf-8")

    bad = verify_readiness(root=tmp_path)
    assert bad["status"] == "BLOCKED"
    assert any("SSOT_HEAD_MISMATCH" in e for e in bad["errors"])

    (tmp_path / "docs/AI_DELTA.md").write_text("> (head=P537 | next=P538)\n", encoding="utf-8")
    good = verify_readiness(root=tmp_path)
    assert good["status"] == "READY"
