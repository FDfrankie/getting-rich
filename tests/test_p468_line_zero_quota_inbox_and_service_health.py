from __future__ import annotations

import os

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

from notifications import line_bot_handler as lbh
from notifications.line_notifier import record_pending_line_notice
from scripts import line_ops_cli
from scripts.consolidate_ai_tuned_pool import _candidate_hash, consolidate_pool
from worldquant_brain.near_miss_rescuer import build_rescue_mutations


def test_p468_rich_menu_3x3_layout_updated() -> None:
    by_pos = {(c[0], c[1]): (c[3], c[4], c[5]) for c in line_ops_cli.BUTTON_CELLS}
    assert by_pos[(1, 1)] == ("服務體檢", "4-Service Health", "服務體檢")
    assert by_pos[(1, 2)] == ("領取通知", "Free Reply Inbox", "領取通知")
    assert by_pos[(2, 2)] == ("測試與推送", "Pytest + Git Push", "測試與推送")
    assert len(line_ops_cli.RICH_MENU_SPEC["areas"]) == 9


def test_p468_zero_quota_inbox_empty_and_dedup(tmp_path: Path, monkeypatch) -> None:
    dp = tmp_path / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    pool_dir = tmp_path / "ai_tuned_alphas"
    pool_dir.mkdir(parents=True, exist_ok=True)
    (pool_dir / "ai_tuned_batch_master.json").write_text(
        json.dumps([{"expression": "rank(close)"}, {"expression": "rank(open)"}]),
        encoding="utf-8",
    )
    monkeypatch.setattr(lbh, "_is_brain_miner_running", lambda: True)
    monkeypatch.setattr(lbh, "_is_process_running", lambda pat: pat != "web_ui")

    replies: list[list[str]] = []
    res_empty = lbh.handle_line_text_command(
        "領取通知",
        user_id=os.getenv("LINE_USER_ID", ""), reply_token="rt_empty",
        root=tmp_path,
        state_dir=dp,
        replier=lambda _rt, msgs: replies.append(list(msgs)),
    )
    assert res_empty["ok"] is True
    assert res_empty["action"] == "FREE_REPLY_INBOX"
    assert "目前無未讀告警" in replies[-1][0]
    assert "Miner 🟢" in replies[-1][0]
    assert "WebUI ⚪停用" in replies[-1][0]
    assert "2 支" in replies[-1][0]

    for i in range(18):
        record_pending_line_notice(dp, f"Alert #{i}: test message", category="async")
    record_pending_line_notice(dp, "Alert #17: test message", category="async")
    record_pending_line_notice(dp, "Alert #17: test message", category="async")

    res_full = lbh.handle_line_text_command(
        "inbox",
        user_id=os.getenv("LINE_USER_ID", ""), reply_token="rt_full",
        root=tmp_path,
        state_dir=dp,
        replier=lambda _rt, msgs: replies.append(list(msgs)),
    )
    assert res_full["ok"] is True
    body = replies[-1][0]
    assert "免費收件匣" in body
    assert "其餘" in body and "已摘要省略" in body
    assert lbh.pop_pending_line_notices(dp) == []


def test_p468_service_health_and_restart_commands(tmp_path: Path, monkeypatch) -> None:
    dp = tmp_path / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    (dp / "brain_pending_status.json").write_text(
        json.dumps({"updated_at_utc": "2026-12-19T08:00:00Z"}),
        encoding="utf-8",
    )
    (dp / "crypto_bot_heartbeat.json").write_text(
        json.dumps({"updated_at_utc": "2026-12-19T08:01:00Z", "total_equity_usdt": 5000.0}),
        encoding="utf-8",
    )
    (dp / "crypto_pnl_status.json").write_text(
        json.dumps({
            "exchange": {
                "total_equity_usdt": 5000.0,
                "open_positions": [{"symbol": "LINK/USDT", "notional": 2500.0}],
            }
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(lbh, "_is_brain_miner_running", lambda: True)
    monkeypatch.setattr(lbh, "_is_process_running", lambda _pat: True)
    monkeypatch.setattr(lbh, "_is_auth_cooldown_active", lambda _sd: None)

    replies: list[list[str]] = []
    res_h = lbh.handle_line_text_command(
        "服務體檢",
        user_id=os.getenv("LINE_USER_ID", ""), reply_token="rt_h",
        root=tmp_path,
        state_dir=dp,
        replier=lambda _rt, msgs: replies.append(list(msgs)),
    )
    assert res_h["ok"] is True
    assert res_h["action"] == "SERVICE_HEALTH"
    txt = replies[-1][0]
    assert "Quant_BrainMiner：🟢" in txt
    assert "0.50x" in txt
    assert "1 筆" in txt

    res_c = lbh.handle_line_text_command(
        "重啟服務 crypto",
        user_id=os.getenv("LINE_USER_ID", ""), reply_token="rt_rc",
        root=tmp_path,
        state_dir=dp,
        replier=lambda _rt, msgs: replies.append(list(msgs)),
    )
    assert res_c["ok"] is True
    assert (dp / "crypto_restart_request.flag").is_file()


def test_p468_consolidate_ai_tuned_pool_dry_run_and_apply(tmp_path: Path) -> None:
    pool = tmp_path / "ai_tuned_alphas"
    pool.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / "alpha_vault.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE ai_tuned_ingest_history (candidate_hash TEXT PRIMARY KEY, parent_alpha_id TEXT, batch_id TEXT, expression TEXT, region TEXT, status TEXT, ingested_at TEXT)"
    )
    dispatched_hash = _candidate_hash("USA", "rank(close)", 4, "SUBINDUSTRY", 0.08)
    conn.execute(
        "INSERT INTO ai_tuned_ingest_history VALUES (?, '', 'b0', 'rank(close)', 'USA', 'DISPATCHED', '2026-12-19T00:00:00Z')",
        (dispatched_hash,),
    )
    conn.commit()
    conn.close()

    (pool / "ai_tuned_batch_master.json").write_text(
        json.dumps([
            {"expression": "rank(close)", "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "decay": 4, "neutralization": "SUBINDUSTRY", "truncation": 0.08}},
            {"expression": "rank(open)", "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "decay": 4, "neutralization": "SUBINDUSTRY", "truncation": 0.08}},
        ]),
        encoding="utf-8",
    )
    (pool / "ai_tuned_batch_20261219_1200.json").write_text(
        json.dumps({
            "batch_id": "b1",
            "candidates": [
                {"expression": "rank(open)", "settings": {"region": "USA", "universe": "TOP3000", "delay": 1, "decay": 4, "neutralization": "SUBINDUSTRY", "truncation": 0.08}},
                {"expression": "rank(vwap)", "settings": {"region": "EUR", "universe": "TOP2500", "delay": 1, "decay": 6, "neutralization": "SECTOR", "truncation": 0.05}},
            ],
        }),
        encoding="utf-8",
    )

    dry = consolidate_pool(tmp_path, db_path=db_path, apply_changes=False)
    assert dry["files_before"] == 2
    assert dry["skipped_dispatched"] == 1
    assert dry["skipped_duplicate"] == 1
    assert dry["kept_pending"] == 2
    assert (pool / "ai_tuned_batch_20261219_1200.json").is_file()

    app = consolidate_pool(tmp_path, db_path=db_path, apply_changes=True)
    assert app["archived_files"] == 1
    assert app["files_after"] == 1
    assert not (pool / "ai_tuned_batch_20261219_1200.json").is_file()
    assert (pool / "_archive" / "ai_tuned_batch_20261219_1200.json").is_file()
    saved = json.loads((pool / "ai_tuned_batch_master.json").read_text(encoding="utf-8"))
    assert len(saved) == 2


def test_p468_is_ladder_stabilize_mutation_and_war_room_queue_type(tmp_path: Path) -> None:
    muts = build_rescue_mutations(
        "group_rank(ts_zscore(fnd109_score, 20), subindustry)",
        region="JPN",
        fail_reason="IS_LADDER_SHARPE",
    )
    ladder = [m for m in muts if m.get("strategy") == "is_ladder_stabilize_decay10"]
    assert len(ladder) == 1
    assert "ts_decay_linear(" in ladder[0]["expression"]
    assert ladder[0]["decay"] == 8
    assert ladder[0]["truncation"] == 0.04

    from web_ui.telemetry_reader import TelemetryReaderMixin

    class _Dummy(TelemetryReaderMixin):
        pass

    assert callable(_Dummy().get_gold_consultant_war_room)
    assert "queue_type" in Path("C:/quant/炒幣/web_ui/telemetry_reader.py").read_text(encoding="utf-8")
    assert '"/api/crypto/guardrails"' in Path("C:/quant/炒幣/web_ui/server.py").read_text(encoding="utf-8")


def test_p468_partial_fill_qty_reduces_position_accurately(tmp_path: Path, monkeypatch) -> None:
    from crypto_trading.bot_runner import CryptoTradingBot

    monkeypatch.setenv("TRADING_MODE", "BINANCE_TESTNET")
    monkeypatch.setenv("STATE_DB_PATH", str(tmp_path / "pf.db"))
    bot = CryptoTradingBot(symbol="LINK/USDT", strategy=SimpleNamespace(preferred_timeframe="1h"))
    bot.is_live_mode = True
    bot.position_side = "LONG"
    bot.position = 275.88
    bot.entry_price = 7.55
    bot.entry_fee_usdt = 0.50
    bot.exchange_adapter = SimpleNamespace()
    bot.order_manager = SimpleNamespace(
        has_unknown_orders=lambda _sym: False,
        execute_with_idempotency=lambda **kw: {
            "success": True,
            "state": "PARTIALLY_FILLED",
            "filled_qty": 101.44,
            "price": 7.695,
            "exchange_order_id": "OID_PF_1",
        },
    )
    bot.sync = SimpleNamespace(
        record_order=lambda **kw: None,
        record_trade_log=lambda **kw: None,
        record_post_mortem=lambda **kw: None,
        update_position=lambda **kw: None,
    )
    ok = bot.execute_order("SELL", 275.88, 7.695, reason="partial_close", reduce_only=True, prefer_maker=True)
    assert ok is True
    assert abs(bot.position - (275.88 - 101.44)) < 0.01
    assert bot.position_side == "LONG"
