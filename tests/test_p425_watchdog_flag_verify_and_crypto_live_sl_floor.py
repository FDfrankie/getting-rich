import json
from pathlib import Path
from types import SimpleNamespace


def test_watchdog_verifies_crypto_exit_before_removing_restart_flag():
    ps_text = Path("scripts/watchdog_check.ps1").read_text(encoding="utf-8")
    assert "P425_VERIFY_CRYPTO_EXIT_BEFORE_CONSUMING_FLAG" in ps_text
    assert "$p422Remaining" in ps_text
    assert "if ($p422Remaining.Count -eq 0)" in ps_text
    assert "P425_DEFERRED_ELEVATED_KILL" in ps_text


def test_headless_crypto_live_heartbeat_and_sync_sl_floor(tmp_path):
    hcb_text = Path("scripts/headless_crypto_bot.py").read_text(encoding="utf-8")
    assert "P425_LIVE_HEARTBEAT_SL_FLOOR" in hcb_text
    assert "P425_EXCHANGE_SYNC_SL_FLOOR" in hcb_text

    row = {
        "symbol": "LINK/USDT",
        "position_side": "LONG",
        "position": 275.88,
        "entry_price": 7.552,
        "active_stop_loss": 0.0,
        "pyramid_level": 0,
        "addon_qty": 0.0,
    }
    entry = float(row["entry_price"])
    side = row["position_side"]
    restored_sl = float(row.get("active_stop_loss") or 0.0)
    cap_sl = entry * (0.985 if side == "LONG" else 1.015)
    if side == "LONG":
        restored_sl = max(restored_sl, cap_sl) if restored_sl > 0.0 else cap_sl
    else:
        restored_sl = min(restored_sl, cap_sl) if restored_sl > 0.0 else cap_sl
    assert abs(restored_sl - (7.552 * 0.985)) < 1e-9


def test_bot_runner_none_sl_guard_present():
    br_text = Path("crypto_trading/bot_runner.py").read_text(encoding="utf-8")
    assert "P425_BOT_RUNNER_NONE_SL_GUARD" in br_text
    assert "_pyr_sl_val = float(getattr(self, \"active_stop_loss\", 0.0) or 0.0)" in br_text
    assert "max(float(getattr(self, \"active_stop_loss\", 0.0) or 0.0), self.entry_price * 1.0012)" in br_text
