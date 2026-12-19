from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from notifications import line_bot_handler as lbh


def test_p463_brain_panel_js_renders_miner_stale_and_master_total() -> None:
    js = (ROOT / "web_ui" / "static" / "js" / "brain_panel.js").read_text(encoding="utf-8")
    assert "d.miner_stale" in js
    assert "d.telemetry_age_min" in js
    assert "pool.master_total" in js
    assert "classList.toggle('text-amber', Boolean(d.miner_stale))" in js


def test_p463_line_status_report_flags_stale_brain_miner(monkeypatch, tmp_path: Path) -> None:
    dp = tmp_path / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    stale_utc = (datetime.now(timezone.utc) - timedelta(minutes=65)).isoformat()
    (dp / "brain_pending_status.json").write_text(
        json.dumps(
            {
                "updated_at_utc": stale_utc,
                "updated_at_taipei": "2026-12-19 11:40:44+08:00",
                "pending_count": 14,
                "candidate_pool_counts": {"SUBMITTED": 27},
                "miner_stats": {"accepted": 40, "submitted": 27},
            }
        ),
        encoding="utf-8",
    )
    (dp / "crypto_pnl_status.json").write_text(
        json.dumps({"crypto_bot_running": True, "trading_mode": "BINANCE_TESTNET"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(lbh, "_is_brain_miner_running", lambda: True)
    monkeypatch.setattr(lbh, "_load_brain_cookies_into_session", lambda _s: None)

    report = lbh._build_status_report(tmp_path, tmp_path)
    assert "🟡 停滯 (" in report
    assert "Miner 🟢 運行中" not in report
