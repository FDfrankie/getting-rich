"""P275 tests: verify reboot & Labs OCR Windows batch launchers."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_p275_reboot_launcher_covers_all_5_core_services() -> None:
    bat = ROOT / "重開機的時候點我.bat"
    assert bat.exists(), "Missing 重開機的時候點我.bat"
    raw = bat.read_bytes()
    assert b"\r\n" in raw, "Windows .bat must use CRLF line endings"
    txt = raw.decode("utf-8")
    assert "P275_REBOOT_LAUNCHER_V2" in txt
    for token in (
        "web_ui\\app.py",
        "headless_brain_miner.py",
        "headless_crypto_bot.py",
        "line_webhook_server.py",
        "line_ops_cli.py",
        "line_tunnel_runner.py",
        "-WindowStyle Hidden",
        "BRAIN_DISABLE_WEB_UI_MINER=true",
    ):
        assert token in txt, f"Missing expected token in reboot bat: {token}"
    # Safety red lines: never touch .env or force auto-submit off
    assert "BRAIN_AUTO_SUBMIT_ENABLED=false" not in txt
    assert "live_order_entry_approved" not in txt


def test_p275_labs_ocr_launcher_standalone_and_safe() -> None:
    bat = ROOT / "啟動Labs_OCR橋接.bat"
    assert bat.exists(), "Missing 啟動Labs_OCR橋接.bat"
    raw = bat.read_bytes()
    assert b"\r\n" in raw, "Windows .bat must use CRLF line endings"
    txt = raw.decode("utf-8")
    assert "P275_LABS_OCR_LAUNCHER_V1" in txt
    assert "labs_ocr_bridge.py" in txt
    assert "PYTHONIOENCODING=utf-8" in txt
    assert "-WindowStyle Hidden" in txt


def test_all_root_bat_launchers_crlf_utf8_and_complete() -> None:
    expected_bats = (
        "啟動量化交易平台.bat",
        "重開機的時候點我.bat",
        "停止背景程式.bat",
        "查看加密貨幣盈虧.bat",
        "啟動Labs_OCR橋接.bat",
    )
    for name in expected_bats:
        raw = (ROOT / name).read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"{name} must not have UTF-8 BOM"
        assert b"\r\n" in raw and raw.count(b"\n") == raw.count(b"\r\n"), f"{name} must use strict CRLF"
        txt = raw.decode("utf-8")
        assert "chcp 65001" in txt, f"{name} must enable UTF-8 console codepage 65001"

    web_bat = (ROOT / "啟動量化交易平台.bat").read_text(encoding="utf-8")
    assert "PYTHONIOENCODING=utf-8" in web_bat
    assert "web_ui\\app.py" in web_bat
    assert ":8999" in web_bat

    stop_bat = (ROOT / "停止背景程式.bat").read_text(encoding="utf-8")
    for tok in ("Quant_LineWebhook", "Quant_LineTunnel", "line_webhook_server", "labs_ocr_bridge", "cloudflared"):
        assert tok in stop_bat, f"停止背景程式.bat missing {tok}"

    pnl_bat = (ROOT / "查看加密貨幣盈虧.bat").read_text(encoding="utf-8")
    for tok in ("crypto_pnl_status.json", "unrealized_pnl_usdt", "realized_pnl_usdt", "clean_post_p170"):
        assert tok in pnl_bat, f"查看加密貨幣盈虧.bat missing {tok}"
