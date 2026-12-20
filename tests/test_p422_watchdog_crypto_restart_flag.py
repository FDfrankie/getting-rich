from pathlib import Path


def test_p422_watchdog_consumes_crypto_restart_flag():
    ps1 = Path("scripts/watchdog_check.ps1")
    text = ps1.read_text(encoding="utf-8")
    assert "P422_WATCHDOG_CRYPTO_RESTART_FLAG" in text
    assert "crypto_restart_request.flag" in text
    assert ("QUANT_STATE_DIR" in text) or ("$localStateDir" in text)
    assert "Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue" in text
    assert "Remove-Item -Path $fp -Force -ErrorAction SilentlyContinue" in text


def test_p422_watchdog_block_precedes_launch_section():
    ps1 = Path("scripts/watchdog_check.ps1")
    text = ps1.read_text(encoding="utf-8")
    idx_flag = text.index("P422_WATCHDOG_CRYPTO_RESTART_FLAG")
    idx_launch = text.index("# 3. Keep headless_crypto_bot.py running")
    assert idx_flag < idx_launch


def test_p422_watchdog_balanced_braces():
    ps1 = Path("scripts/watchdog_check.ps1")
    text = ps1.read_text(encoding="utf-8")
    assert text.count("{") == text.count("}")
