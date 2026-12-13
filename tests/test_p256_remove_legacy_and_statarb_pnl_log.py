"""Unit tests for P256 legacy removal & StatArb realized PnL logging."""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_p256_no_legacy_wording_in_line_bot_and_lf() -> None:
    lbh = PROJECT_ROOT / "notifications" / "line_bot_handler.py"
    if lbh.exists():
        raw = lbh.read_bytes()
        assert b"\r\n" not in raw
        txt = raw.decode("utf-8")
        assert "歷史舊帳" not in txt
        assert "P256_CLEAN_SINGLE_CRYPTO_PNL" in txt

    sa = PROJECT_ROOT / "crypto_trading" / "strategies" / "cross_sectional_crypto_alpha.py"
    if sa.exists():
        raw = sa.read_bytes()
        assert b"\r\n" not in raw
        txt = raw.decode("utf-8")
        assert "P256_STATARB_RECORD_TRADE_LOG" in txt
        assert "record_trade_log(" in txt
