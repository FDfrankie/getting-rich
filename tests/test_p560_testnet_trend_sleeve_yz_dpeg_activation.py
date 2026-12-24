from __future__ import annotations

from pathlib import Path

from crypto_trading.multi_symbol_runner import _resolve_trend_sleeve_symbols


def test_p560_trend_sleeve_used_notional_uses_dynamic_symbols(monkeypatch) -> None:
    monkeypatch.setenv("CRYPTO_TREND_SLEEVE_SYMBOLS", "ETH/USDT,BNB/USDT,LINK/USDT,SUI/USDT")
    syms = _resolve_trend_sleeve_symbols()
    assert syms == ("ETH/USDT", "BNB/USDT", "LINK/USDT", "SUI/USDT")
    src = (Path(__file__).resolve().parent.parent / "crypto_trading" / "multi_symbol_runner.py").read_text(encoding="utf-8")
    assert "_sleeve_syms = _resolve_trend_sleeve_symbols()" in src
    assert "if _normalize_usdt_symbol(k) in _sleeve_syms" in src


def test_p560_watchdog_activates_testnet_only_sleeve_yz_and_dpeg() -> None:
    ps1 = (Path(__file__).resolve().parent.parent / "scripts" / "watchdog_check.ps1").read_text(encoding="utf-8")
    assert "if (-not $isLiveEntryApproved)" in ps1
    assert '$env:CRYPTO_TREND_SLEEVE_TESTNET_ENABLED = "true"' in ps1
    assert '$env:CRYPTO_TREND_SLEEVE_BUDGET_RATIO = "0.75"' in ps1
    assert '$env:CRYPTO_VT_VOL_ESTIMATOR = "yz"' in ps1
    assert '$env:CRYPTO_DPEG_PASSIVE_REPRICE_ENABLED = "true"' in ps1
