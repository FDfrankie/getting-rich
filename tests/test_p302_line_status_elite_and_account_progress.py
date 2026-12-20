#!/usr/bin/env python3
from __future__ import annotations

import os

import json
from pathlib import Path

from notifications import line_bot_handler as lbh


def test_status_report_shows_account_progress_and_elite_list(tmp_path: Path) -> None:
    dp = tmp_path / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    (dp / "brain_pending_status.json").write_text(
        json.dumps(
            {
                "pending_count": 12,
                "candidate_pool_counts": {"SUBMITTED": 24},
                "miner_stats": {"completed": 88, "accepted": 5},
                "pending_alphas": [
                    {
                        "alpha_id": "ELITE99",
                        "sharpe": 2.35,
                        "fitness": 1.48,
                        "turnover": 0.14,
                        "score": 87.5,
                        "settings": {"region": "ASI"},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (dp / "crypto_pnl_status.json").write_text(
        json.dumps({"trading_mode": "BINANCE_TESTNET", "crypto_bot_running": True, "exchange": {"total_equity_usdt": 5000.0}}),
        encoding="utf-8",
    )
    (dp / "brain_account_telemetry.json").write_text(
        json.dumps(
            {
                "ok": True,
                "fetched_ts": 9999999999.0,
                "level": "GOLD",
                "rank": 120,
                "alpha_count": 24,
                "pyramid_filled": 8,
                "pyramid_total": 12,
                "osmosis_score": 1.42,
                "osmosis_regions": 3,
                "next_goal": {
                    "next_target": "Expert",
                    "gaps": ["Alpha差16支", "Pyramid差4格", "Osmosis缺1區"],
                },
            }
        ),
        encoding="utf-8",
    )
    out = lbh._build_status_report(tmp_path, dp)
    assert "帳號進度" in out
    assert "GOLD #120" in out
    assert "Pyramid 8/12" in out
    assert "Osmosis 1.42(3區)" in out
    assert "距Expert" in out
    assert "菁英列表" in out
    assert "ELITE99" in out
    assert "Labs 橋接" not in out
    assert "BRAIN Pending / 已提交" not in out


def test_account_progress_and_elite_list_commands(tmp_path: Path) -> None:
    dp = tmp_path / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    (dp / "brain_account_telemetry.json").write_text(
        json.dumps(
            {
                "ok": True,
                "fetched_ts": 9999999999.0,
                "level": "GOLD",
                "rank": 88,
                "alpha_count": 30,
                "pyramid_filled": 9,
                "pyramid_total": 12,
                "osmosis_score": 1.65,
                "osmosis_regions": 3,
                "pyramid_missing_themes": ["EUR D1 Analyst"],
                "next_goal": {
                    "next_target": "Expert",
                    "gaps": ["Alpha差10支", "Pyramid差3格"],
                },
            }
        ),
        encoding="utf-8",
    )
    replies: list[list[str]] = []
    res = lbh.handle_line_text_command(
        "帳號進度",
        user_id=os.getenv("LINE_USER_ID", ""), reply_token="rt1",
        root=tmp_path,
        state_dir=dp,
        replier=lambda _rt, msgs: replies.append(msgs),
    )
    assert res["ok"] is True
    assert res["action"] == "ACCOUNT_PROGRESS"
    assert replies and "GOLD #88" in replies[0][0]
    assert "EUR D1 Analyst" in replies[0][0]

    replies.clear()
    res2 = lbh.handle_line_text_command(
        "菁英列表",
        user_id=os.getenv("LINE_USER_ID", ""), reply_token="rt2",
        root=tmp_path,
        state_dir=dp,
        replier=lambda _rt, msgs: replies.append(msgs),
    )
    assert res2["ok"] is True
    assert res2["action"] == "POSITIONS_ELITES"
