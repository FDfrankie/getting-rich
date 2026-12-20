from __future__ import annotations

import os

import json
import sqlite3
from pathlib import Path

from worldquant_brain.ai_tuned_pool_loader import _is_region_locked, load_ai_tuned_pool_batch
from worldquant_brain.corr_immune import CorrImmuneTracker, load_region_field_index
from worldquant_brain.two_stage_funnel import TwoStageAlphaFunnel


def test_amr_is_unlocked_in_ai_tuned_pool_loader(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("BRAIN_UNLOCK_GRANDMASTER", "false")
    assert _is_region_locked("AMR") is False
    assert _is_region_locked("KOR") is True
    assert _is_region_locked("TWN") is True
    assert _is_region_locked("HKG") is True

    pool_dir = tmp_path / "ai_tuned"
    pool_dir.mkdir(parents=True, exist_ok=True)
    batch_file = pool_dir / "ai_tuned_batch_20261218_0300.json"
    payload = {
        "batch_id": "20261218_0300",
        "candidates": [
            {
                "expression": "group_rank(ts_delta(close, 5), subindustry)",
                "settings": {
                    "region": "AMR",
                    "universe": "TOP600",
                    "delay": 1,
                    "decay": 4,
                    "neutralization": "SUBINDUSTRY",
                    "truncation": 0.05,
                },
                "priority": 95,
            }
        ],
    }
    batch_file.write_text(json.dumps(payload), encoding="utf-8")
    db_path = tmp_path / "vault.db"
    res = load_ai_tuned_pool_batch(db_path, limit=5, pool_dir=pool_dir)
    assert len(res) == 1
    assert res[0]["settings"]["region"] == "AMR"
    assert res[0]["settings"]["universe"] == "TOP600"


def test_funnel_indexes_and_corr_immune_cache(tmp_path: Path) -> None:
    db_path = tmp_path / "vault.db"
    TwoStageAlphaFunnel(db_path=db_path)
    with sqlite3.connect(str(db_path)) as conn:
        idxs = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()}
        assert "idx_funnel_ref_expression" in idxs
        assert "idx_funnel_ref_outcome" in idxs
        assert "idx_funnel_ref_stage_updated" in idxs

    cache_file = tmp_path / "region_fields_cache.json"
    cache_file.write_text(json.dumps({"regions": {"USA": {"pv1": ["close", "volume"]}}}), encoding="utf-8")
    idx1 = load_region_field_index(cache_path=cache_file, db_path=db_path)
    idx2 = load_region_field_index(cache_path=cache_file, db_path=db_path)
    assert idx1 is idx2
    assert "close" in idx1["fields_by_region"]["USA"]

    tracker = CorrImmuneTracker(db_path)
    assert tracker.corr_fail_counts == {}


def test_line_bot_natural_replies_and_biometrics_dedup(tmp_path: Path, monkeypatch) -> None:
    from notifications.line_bot_handler import handle_line_text_command
    from notifications.line_notifier import (
        _record_line_push_health,
        pop_pending_line_notices,
        record_pending_line_notice,
    )

    monkeypatch.setenv("QUANT_LOCAL_STATE_DIR", str(tmp_path))
    _record_line_push_health(ok=False, status_code=429, error="HTTP 429", state_dir=tmp_path)

    record_pending_line_notice(tmp_path, "[BRAIN 生物辨識到期] 時間：17:14", category="push_http_429")
    record_pending_line_notice(tmp_path, "[BRAIN 生物辨識到期] 時間：17:19", category="push_http_429")
    record_pending_line_notice(tmp_path, "[BRAIN 生物辨識到期] 時間：17:24", category="push_http_429")
    record_pending_line_notice(tmp_path, "✅ Persona 驗證成功！", category="persona_ok")
    notices = pop_pending_line_notices(tmp_path)
    assert len(notices) == 1
    assert "Persona 驗證成功" in notices[0]["text"]

    replied: list[list[str]] = []
    res_q = handle_line_text_command(
        "今天幣怎麼樣",
        user_id=os.getenv("LINE_USER_ID", ""), reply_token="rt_nlp",
        root=tmp_path,
        state_dir=tmp_path,
        replier=lambda _tok, msgs: replied.append(list(msgs)) or {"ok": True},
    )
    assert res_q["ok"] is True
    assert res_q["action"] == "REPORT_NLP"
    assert not (tmp_path / "OWNER_INBOX.md").exists()
    assert "HTTP 429" not in replied[0][0]

    replied_hi: list[list[str]] = []
    res_hi = handle_line_text_command(
        "哈囉",
        user_id=os.getenv("LINE_USER_ID", ""), reply_token="rt_hi",
        root=tmp_path,
        state_dir=tmp_path,
        replier=lambda _tok, msgs: replied_hi.append(list(msgs)) or {"ok": True},
    )
    assert res_hi["ok"] is True
    assert res_hi["action"] == "NOOP"

