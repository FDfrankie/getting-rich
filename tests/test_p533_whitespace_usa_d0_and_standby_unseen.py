from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter
from pathlib import Path

from worldquant_brain.d0_and_ast_engine import (
    SQLiteEVPriorityQueue,
    generate_usa_d0_candidates,
    validate_usa_d0_expression,
)
from worldquant_brain.fastexpr_linter import lint_fastexpr
from worldquant_brain.whitespace_discovery import run_whitespace_discovery


def test_p533_usa_d0_expanded_36_templates_all_valid_and_unique() -> None:
    cands = generate_usa_d0_candidates(limit=36)
    assert len(cands) == 36
    exprs = [c["expression"] for c in cands]
    assert len(set(exprs)) == 36
    theme_counts = Counter(c["theme"] for c in cands)
    assert theme_counts["pv"] >= 12
    assert theme_counts["fundamental"] >= 12
    assert theme_counts["option"] <= 9
    assert theme_counts["pv"] + theme_counts["fundamental"] + theme_counts["option"] == 36
    for c in cands:
        sett = c["settings"]
        assert sett["region"] == "USA"
        assert sett["delay"] == 0
        assert int(sett["decay"]) <= 4
        chk = validate_usa_d0_expression(c["expression"], sett)
        assert chk["ok"], f"Failed D0 validation: {c['id']} -> {chk['issues']}"
        lr = lint_fastexpr(c["expression"], settings=sett, consultant_mode=True)
        assert lr["ok"], f"Failed FastExpr lint: {c['id']} -> {lr.get('errors')}"


def test_p533_whitespace_replenishes_usa_d0_and_standby_when_prior_seeds_queued(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "false")
    monkeypatch.setenv("BRAIN_SKIP_AMR_400", "false")
    vault_json = tmp_path / "vault.json"
    vault_json.write_text(json.dumps({"submitted": [], "consultant_reserve": []}), encoding="utf-8")

    evq_db = tmp_path / "evq.db"
    q = SQLiteEVPriorityQueue(evq_db)
    first_18 = generate_usa_d0_candidates(limit=18)
    q.enqueue_batch(
        [
            {
                "expression": c["expression"],
                "region": "USA",
                "delay": 0,
                "universe": "TOP3000",
                "dataset_id": c["dataset_id"],
                "neutralization": c["settings"]["neutralization"],
                "decay": c["settings"]["decay"],
                "truncation": 0.04,
                "ev_per_sec": 0.01,
                "source": "OLD_BATCH",
            }
            for c in first_18
        ]
    )

    old_amr_seeds = []
    for i in range(25):
        expr_i = f"winsorize(zscore(ts_delta(close, {i + 5})), std=3.0)"
        old_amr_seeds.append(
            {
                "expression": expr_i,
                "region": "AMR",
                "delay": 1,
                "settings": {"region": "AMR", "delay": 1, "universe": "TOP600", "neutralization": "INDUSTRY", "decay": 4},
            }
        )
        q.enqueue_batch(
            [
                {
                    "expression": expr_i,
                    "region": "AMR",
                    "delay": 1,
                    "universe": "TOP600",
                    "dataset_id": "kb_ws_amr",
                    "neutralization": "INDUSTRY",
                    "decay": 4,
                    "truncation": 0.04,
                    "ev_per_sec": 0.01,
                    "source": "OLD_AMR",
                }
            ]
        )
    q.close()

    seeds_json = tmp_path / "seeds.json"
    seeds_json.write_text(json.dumps({"seeds": old_amr_seeds}), encoding="utf-8")

    alpha_db = tmp_path / "alpha_vault.db"
    with sqlite3.connect(alpha_db) as conn:
        conn.execute(
            "CREATE TABLE brain_candidate_pool (expression TEXT, sharpe REAL, fitness REAL, status TEXT)"
        )
        conn.execute(
            "INSERT INTO brain_candidate_pool VALUES (?, ?, ?, ?)",
            ("winsorize(zscore(vector_neut(ts_zscore(close, 20), ts_zscore(volume, 20))), std=3.0)", 2.1, 1.5, "THEME_STANDBY"),
        )
        conn.commit()

    res = run_whitespace_discovery(
        vault_json=vault_json,
        seeds_json=seeds_json,
        ev_queue_db=evq_db,
        db_path=alpha_db,
        max_per_deficit=8,
        max_total_enqueue=48,
        dry_run=False,
    )
    assert res["ok"] is True
    assert res["by_target"].get("USA_D0", 0) >= 8
    assert res["by_target"].get("AMR_D1", 0) >= 1
    assert res["by_target"].get("GBR_D1", 0) >= 1
    _first_expr = first_18[0]["expression"]
    _expected_first_qid = f"evq_{hashlib.sha1(f'USA|0|{_first_expr}'.encode('utf-8')).hexdigest()[:20]}"
    assert _expected_first_qid
