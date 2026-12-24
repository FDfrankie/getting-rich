from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.auto_health_and_agy_queue import run_monitor


def test_p553_miner_service_hot_8x10_and_ai_streak_settings() -> None:
    src = (ROOT / "worldquant_brain" / "miner_service.py").read_text(encoding="utf-8")
    assert "_init_cap = _max_ms_cap" in src
    assert '"remaining": 0, "cap": max(4, min(6, eff_batch))' in src
    assert '_timeout_backoff["remaining"] = 4' in src
    assert 'os.getenv("BRAIN_AI_STREAK_CAP", "6")' in src
    assert "P553_AI_STREAK_BOOST_8X10" in src


def test_p553_eight_track_queue_priority_dedup_and_reopen(tmp_path: Path) -> None:
    dp = tmp_path / "data_persistence"
    pool = tmp_path / "ai_tuned_alphas"
    dp.mkdir(parents=True, exist_ok=True)
    pool.mkdir(parents=True, exist_ok=True)
    (pool / "ai_tuned_batch_master.json").write_text(
        json.dumps({"alphas": [{"expression": f"rank(close+{i})"} for i in range(1200)]}),
        encoding="utf-8",
    )
    (dp / "crypto_pnl_status.json").write_text(
        json.dumps({"exchange_realized_net_pnl_usdt": 87.84, "local_ledger_net_pnl_usdt": -146.37}),
        encoding="utf-8",
    )
    (dp / "failed_checks_feedback.json").write_text(
        json.dumps({"items": [{"id": i} for i in range(28)]}),
        encoding="utf-8",
    )

    t0 = datetime(2026, 12, 21, 15, 0, 0, tzinfo=timezone.utc)
    r1 = run_monitor(tmp_path, write_queue=True, now=t0)
    assert r1["zero_pruning_policy"] is True
    assert r1["summary"]["pending"] == 8
    assert r1["items"][0]["priority"] == "P0_CRITICAL"

    r2 = run_monitor(tmp_path, write_queue=True, now=t0 + timedelta(minutes=15))
    assert r2["summary"]["total"] == 8
    assert r2["summary"]["added_this_run"] == 0
    assert r2["summary"]["refreshed_this_run"] == 8

    q_path = dp / "agy_backtest_queue.json"
    q_data = json.loads(q_path.read_text(encoding="utf-8"))
    for it in q_data["items"]:
        if it["task_key"] == "brain_failure_root_cause_and_blacklist":
            it["status"] = "DONE"
            it["completed_at_utc"] = "2026-12-21T15:10:00Z"
    q_path.write_text(json.dumps(q_data), encoding="utf-8")

    r3 = run_monitor(tmp_path, write_queue=True, now=t0 + timedelta(hours=5))
    assert r3["summary"]["reopened_this_run"] == 1
    assert r3["summary"]["pending"] == 8
