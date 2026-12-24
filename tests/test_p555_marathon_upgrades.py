from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from crypto_trading.bot_runner import CryptoTradingBot
from crypto_trading.order_manager import OrderManager
from worldquant_brain.local_alpha_prescreener import score_alpha_with_surrogate


def test_p555_surrogate_r3_tok_live_scoring() -> None:
    mp = Path(r"C:\quant_envs\state\models\brain_surrogate_prescreener.pkl")
    if not mp.is_file():
        return
    meta = json.loads(mp.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["corr_model_conditional"] is True
    assert float(meta["corr_calibration"]["val_pass_fp_rate"]) <= 0.08
    res = score_alpha_with_surrogate(
        "hump(group_neutralize(winsorize(rank(ts_zscore(close - vwap, 20)), std=3.0), subindustry), hump=0.003)",
        region="USA",
        dataset_id="pv",
        delay=0,
        model_dir=mp.parent,
    )
    assert res["ok"] is True
    assert res["surrogate_active"] is True
    assert 0.0 <= float(res["pass_prob"]) <= 1.0
    assert 0.0 <= float(res["corr_risk_prob"]) <= 1.0
    assert math.isfinite(float(res["pass_prob"]))
    assert math.isfinite(float(res["corr_risk_prob"]))


def test_p555_non_urgent_reduce_only_retries_gtx_without_taker_fallback(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("BINANCE_TESTNET_MODE", "true")
    monkeypatch.setenv("STATE_DB_PATH", str(tmp_path / "bot_p555.db"))
    calls: list[dict] = []

    class _Adapter:
        is_connected = True
        mock_mode = False

        def fetch_ticker(self, symbol: str):
            return {"symbol": symbol, "bid": 2.000, "ask": 2.002, "last": 2.001}

        def create_order(self, **kwargs):
            calls.append(dict(kwargs))
            if len(calls) == 1:
                raise RuntimeError('{"code":-5022,"msg":"Post Only order will be rejected"}')
            return {
                "success": True,
                "order_id": f"EX_{len(calls)}",
                "status": "closed",
                "filled": kwargs["amount"],
                "average": kwargs.get("price") or 2.002,
                "order": {
                    "id": f"EX_{len(calls)}",
                    "status": "closed",
                    "filled": kwargs["amount"],
                    "avgPrice": kwargs.get("price") or 2.002,
                },
            }

    bot = CryptoTradingBot(
        symbol="XRP/USDT",
        exec_timeframe="4h",
        exchange_adapter=_Adapter(),
        execution_mode="BINANCE_TESTNET",
    )
    bot.order_manager = OrderManager(db_path=str(tmp_path / "bot_p555.db"))
    bot.sync = MagicMock()
    bot.reconciliation_service = SimpleNamespace(is_ready_for_trading=lambda: True)
    bot.position = 100.0
    bot.position_side = "LONG"
    bot.entry_price = 1.98
    bot.entry_fee_usdt = 0.0396

    ok = bot.execute_order(
        "SELL",
        100.0,
        2.001,
        "策略通道離場信號 (Donchian Exit)",
        reduce_only=True,
        prefer_maker=True,
        urgent_exit=False,
    )
    assert ok is True
    assert len(calls) == 2
    assert calls[0]["post_only"] is True and calls[0]["time_in_force"] == "GTX"
    assert calls[1]["post_only"] is True and calls[1]["time_in_force"] == "GTX"
    assert calls[1]["order_type"] == "limit"
    assert calls[1]["price"] > calls[0]["price"]
    stats = bot.get_fee_execution_stats()
    assert stats["maker_fills"] == 1
    assert stats["taker_fills"] == 0
    assert stats["avg_fee_bps"] <= 2.1


def test_p555_urgent_sl_exit_keeps_ioc_fallback(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("BINANCE_TESTNET_MODE", "true")
    monkeypatch.setenv("STATE_DB_PATH", str(tmp_path / "bot_p555_sl.db"))
    calls: list[dict] = []

    class _Adapter:
        is_connected = True
        mock_mode = False

        def fetch_ticker(self, symbol: str):
            return {"symbol": symbol, "bid": 2.000, "ask": 2.002, "last": 2.001}

        def create_order(self, **kwargs):
            calls.append(dict(kwargs))
            if kwargs.get("post_only"):
                raise RuntimeError('{"code":-5022,"msg":"Post Only order will be rejected"}')
            return {
                "success": True,
                "order_id": f"EX_{len(calls)}",
                "status": "closed",
                "filled": kwargs["amount"],
                "average": 2.000,
                "order": {"id": f"EX_{len(calls)}", "status": "closed", "filled": kwargs["amount"], "avgPrice": 2.000},
            }

    bot = CryptoTradingBot(
        symbol="XRP/USDT",
        exec_timeframe="4h",
        exchange_adapter=_Adapter(),
        execution_mode="BINANCE_TESTNET",
    )
    bot.order_manager = OrderManager(db_path=str(tmp_path / "bot_p555_sl.db"))
    bot.sync = MagicMock()
    bot.reconciliation_service = SimpleNamespace(is_ready_for_trading=lambda: True)
    bot.position = 50.0
    bot.position_side = "LONG"
    bot.entry_price = 2.05

    ok = bot.execute_order("SELL", 50.0, 2.001, "SL_Exit", reduce_only=True, prefer_maker=True)
    assert ok is True
    assert len(calls) == 2
    assert calls[1]["order_type"] == "market"
    assert calls[1]["time_in_force"] == "IOC"
    stats = bot.get_fee_execution_stats()
    assert stats["taker_fills"] == 1


def test_p555_walkforward_report_invariants() -> None:
    p = Path(r"C:\quant\炒幣\data_persistence\CRYPTO_WALKFORWARD_PROFITABILITY_REPORT.json")
    assert p.is_file()
    rep = json.loads(p.read_text(encoding="utf-8"))
    assert rep["live_order_entry_approved"] is False
    assert float(rep["top4_12grid_lb_vw_cscv_pbo"]) < 0.15
    assert float(rep["prespecified_eth_sui_link_12grid_pbo"]) < 0.15
    assert len(rep["xrp_vsf_fee_sensitivity_discrete"]) == 5
