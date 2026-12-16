from __future__ import annotations

import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from notifications.line_bot_handler import _build_positions_and_elites_report, _build_profit_report


def test_p335_crypto_report_uses_exchange_income_and_filters_dust(tmp_path: Path, monkeypatch) -> None:
    dp = tmp_path / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    (dp / "brain_pending_status.json").write_text(
        json.dumps({"pending_count": 0, "pending_alphas": [], "pyramid_coverage": {}}),
        encoding="utf-8",
    )
    (dp / "crypto_bot_heartbeat.json").write_text(
        json.dumps({"cycle": 143, "initial_equity_usdt": 5125.55, "pnl_usdt": 221.42}),
        encoding="utf-8",
    )
    (dp / "crypto_pnl_status.json").write_text(
        json.dumps({
            "sqlite": {
                "total_closes": 14,
                "win_rate_pct": 42.86,
                "realized_pnl_usdt": 29.665,
                "total_fees_usdt": 11.7397,
            },
            "exchange": {
                "total_equity_usdt": 5231.2324,
                "free_balance_usdt": 2945.4697,
                "unrealized_pnl_usdt": 142.209,
                "open_positions": [
                    {"symbol": "SOL/USDT:USDT", "side": "SHORT", "size": 77.7, "mark_price": 55.32, "entry_price": 57.17, "unrealized_pnl": 143.59},
                    {"symbol": "LTC/USDT:USDT", "side": "LONG", "size": 0.001, "mark_price": 39.32, "entry_price": 39.86, "unrealized_pnl": -0.0005},
                ],
                "exchange_income": {
                    "realized_pnl_usdt": 232.728,
                    "commission_usdt": -12.2229,
                    "funding_fee_usdt": 0.9958,
                    "net_income_usdt": 221.5009,
                    "records_count": 100,
                },
            },
        }),
        encoding="utf-8",
    )

    monkeypatch.setattr("notifications.line_bot_handler._load_today_brain_submissions", lambda *a, **kw: {"count": 0, "daily_cap": 2, "quota_day": "2026-12-15", "entries": []})
    monkeypatch.setattr("notifications.line_bot_handler.fetch_brain_earnings_summary", lambda *a, **kw: {})
    monkeypatch.setattr("notifications.line_bot_handler._format_brain_earnings_lines", lambda *a, **kw: ["• BRAIN 累計收益：$13.52 USD"])
    _fake_at = types.SimpleNamespace(
        format_account_progress_line=lambda *a, **kw: "🏆 帳號進度：GOLD",
        format_elite_list_block=lambda *a, **kw: "⭐ 菁英列表：0 支可送",
        refresh_brain_account_telemetry=lambda *a, **kw: {},
    )
    monkeypatch.setitem(sys.modules, "worldquant_brain", types.SimpleNamespace(account_telemetry=_fake_at))
    monkeypatch.setitem(sys.modules, "worldquant_brain.account_telemetry", _fake_at)

    report = _build_profit_report(tmp_path, dp)
    assert "本輪 +105.68 USDT" in report
    assert "持倉 1 筆(+1碎倉)" in report
    assert "+221.50 USDT" in report
    assert "手續費 12.22" in report

    pos_report = _build_positions_and_elites_report(tmp_path)
    assert "SOL/USDT" in pos_report
    assert "LTC/USDT" not in pos_report
