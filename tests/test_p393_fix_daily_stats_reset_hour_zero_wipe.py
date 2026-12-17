from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path


TAIPEI_TZ = timezone(timedelta(hours=8))


def _load_handler(path: Path):
    spec = importlib.util.spec_from_file_location("line_bot_handler_p393", str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_p393_reset_hour_mismatch_preserves_totals(tmp_path: Path) -> None:
    target = Path(__file__).resolve().parents[1] / "notifications" / "line_bot_handler.py"
    mod = _load_handler(target)
    ledger = tmp_path / "brain_miner_cumulative_stats.json"
    ledger.write_text(
        json.dumps(
            {
                "active_day": "2026-12-17",
                "reset_hour_taipei": 1,
                "started_at_taipei": "2026-12-17 01:00",
                "totals": {"batches": 5, "mined": 30, "completed": 4, "seeds_promoted": 0, "accepted": 0, "failed": 8},
                "last_session": {"batches": 13, "mined": 73, "completed": 40, "seeds_promoted": 1, "accepted": 0, "failed": 15},
                "daily_history": {},
            }
        ),
        encoding="utf-8",
    )
    now_dt = datetime(2026, 12, 17, 14, 6, tzinfo=TAIPEI_TZ)
    res = mod._update_and_load_cumulative_miner_stats(
        tmp_path,
        {"batches": 13, "mined": 73, "completed": 40, "seeds_promoted": 1, "accepted": 0, "failed": 15},
        now_taipei_dt=now_dt,
        reset_hour_taipei=13,
    )
    assert res["reset_hour_taipei"] == 13
    assert res["totals"]["batches"] == 5
    assert res["totals"]["mined"] == 30
    assert res["totals"]["completed"] == 4


def test_p393_recovers_all_zero_totals_from_live_session(tmp_path: Path) -> None:
    target = Path(__file__).resolve().parents[1] / "notifications" / "line_bot_handler.py"
    mod = _load_handler(target)
    ledger = tmp_path / "brain_miner_cumulative_stats.json"
    ledger.write_text(
        json.dumps(
            {
                "active_day": "2026-12-17",
                "reset_hour_taipei": 13,
                "started_at_taipei": "2026-12-17 13:00",
                "totals": {"batches": 0, "mined": 0, "completed": 0, "seeds_promoted": 0, "accepted": 0, "failed": 0},
                "last_session": {"batches": 13, "mined": 73, "completed": 40, "seeds_promoted": 1, "accepted": 0, "failed": 15},
                "daily_history": {},
            }
        ),
        encoding="utf-8",
    )
    now_dt = datetime(2026, 12, 17, 14, 6, tzinfo=TAIPEI_TZ)
    res = mod._update_and_load_cumulative_miner_stats(
        tmp_path,
        {"batches": 13, "mined": 73, "completed": 40, "seeds_promoted": 1, "accepted": 0, "failed": 15},
        now_taipei_dt=now_dt,
        reset_hour_taipei=13,
    )
    assert res["totals"]["batches"] == 13
    assert res["totals"]["mined"] == 73
    assert res["totals"]["completed"] == 40
