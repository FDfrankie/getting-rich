from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np

from model_governance import governance
from observability import audit_log


def test_governance_overflow_numpy_and_strip_guards(tmp_path: Path) -> None:
    assert governance.ModelManifest._P417_GOVERNANCE_OVERFLOW_ITER_GUARD is True
    mf = governance.ModelManifest.from_dict({
        "model_name": "lgbm",
        "version": "1.0",
        "weights_sha256": "abc",
        "metrics": {"huge": 10**400, "sharpe": 2.1},
    })
    assert mf.metrics == {"sharpe": 2.1}
    ok_ov, ent_ov = governance.validate_ppo_action_distribution([0.5, 10**400])
    assert ok_ov is False and ent_ov == 0.0
    ok_th, ent_th = governance.validate_ppo_action_distribution([0.5, 0.5], min_entropy_threshold=10**400)
    assert ok_th is False and ent_th == 0.0
    ok_np, ent_np = governance.validate_ppo_action_distribution(np.array([0.5, 0.5]))
    assert ok_np is True and ent_np > 0.6
    ok_gen, ent_gen = governance.validate_ppo_action_distribution((x for x in [0.5, 0.5]))
    assert ok_gen is True and ent_gen > 0.6
    model_file = tmp_path / "demo.joblib"
    model_file.write_bytes(b"weights")
    sha = governance.sha256_file(model_file)
    mf_file = tmp_path / "demo_manifest.json"
    mf_file.write_text(json.dumps({"approved_for_inference": True, "weights_sha256": sha}), encoding="utf-8")
    dec = governance.validate_model_manifest(f"  {model_file}  ")
    assert dec.allowed is True and dec.status == "APPROVED"


def test_audit_log_cycle_and_actor_scrub_guards(tmp_path: Path) -> None:
    assert audit_log._P417_AUDIT_CYCLE_AND_ACTOR_GUARD is True
    cyclic_dict: dict = {"api_key": "secret123"}
    cyclic_dict["self"] = cyclic_dict
    scrubbed = audit_log.scrub(cyclic_dict)
    assert scrubbed["api_key"] == "***"
    assert scrubbed["self"] == "[CIRCULAR]"
    cyclic_list: list = []
    cyclic_list.append(cyclic_list)
    assert audit_log.scrub(cyclic_list) == ["[CIRCULAR]"]
    db_path = tmp_path / "audit.db"
    log = audit_log.AuditLog(db_path)
    event_id = log.write(
        component="bot",
        action="run",
        outcome="ok",
        actor="user token=supersecret",
        details=cyclic_dict,
    )
    conn = sqlite3.connect(str(db_path))
    row = conn.execute("SELECT actor, details_json FROM audit_events WHERE event_id=?", (event_id,)).fetchone()
    conn.close()
    assert row is not None
    assert "supersecret" not in row[0]
    assert "[CIRCULAR]" in row[1]
