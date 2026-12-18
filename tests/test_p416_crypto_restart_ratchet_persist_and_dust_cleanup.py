from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

from crypto_trading.strategies.cross_sectional_crypto_alpha import CrossSectionalStatArbRunner
from scripts.headless_crypto_bot import (
    _sync_headless_reconciliation,
    restore_runtime_risk_state_from_heartbeat,
)


def _make_dummy_bot(symbol: str = "SOL/USDT") -> SimpleNamespace:
    return SimpleNamespace(
        symbol=symbol,
        balance_usdt=5000.0,
        position=0.0,
        position_side="FLAT",
        entry_price=0.0,
        active_stop_loss=0.0,
        active_take_profit=0.0,
        entry_fee_usdt=0.0,
        partial_tp_taken=False,
        pyramided=False,
        pyramid_managed_stop=False,
        pyramid_level=0,
        pyramid_last_trigger_px=0.0,
        pyramid_initial_equity=0.0,
        _peak_favorable_px=0.0,
        _pyramid_state=None,
        _bars_held=0,
        _entry_bar_ts=None,
        _last_funding_slot=None,
        _post_exit_cooldown=0,
        _locked_dir_until_reset=0,
        _restored_hb_side=None,
        risk_manager=None,
    )


def test_p416_restore_runtime_risk_state_preserves_short_ratchet_in_testnet(tmp_path: Path) -> None:
    bot = _make_dummy_bot("SOL/USDT")
    mgr = SimpleNamespace(bots={"SOL/USDT": bot}, external_positions_notional={})
    hb_path = tmp_path / "crypto_bot_heartbeat.json"
    hb_path.write_text(
        json.dumps(
            {
                "initial_equity_usdt": 5345.68,
                "symbols": [
                    {
                        "symbol": "SOL/USDT",
                        "position_side": "SHORT",
                        "position": 92.84,
                        "entry_price": 56.6041,
                        "active_stop_loss": 56.45,
                        "active_take_profit": 0.0,
                        "entry_fee_usdt": 1.2,
                        "partial_tp_taken": True,
                        "pyramided": True,
                        "pyramid_managed_stop": True,
                        "pyramid_level": 1,
                        "pyramid_last_trigger_px": 54.8,
                        "pyramid_initial_equity": 5200.0,
                        "peak_favorable_px": 54.40,
                        "base_qty": 77.7,
                        "addon_qty": 15.14,
                        "latched_addon_sl": 55.60,
                        "latched_base_sl": 56.20,
                        "bars_held": 9,
                        "entry_bar_ts": "2026-12-16T15:00:00+00:00",
                        "last_funding_slot": 62410,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    restored = restore_runtime_risk_state_from_heartbeat(mgr, hb_path, "TradingMode.BINANCE_TESTNET")
    assert restored == 1
    assert bot._peak_favorable_px == 54.40
    assert bot.active_stop_loss == 56.45
    assert bot.partial_tp_taken is True
    assert bot.pyramided is True
    assert bot._bars_held == 9
    assert bot._pyramid_state is not None
    assert bot._pyramid_state.peak_favorable_px == 54.40
    assert bot._pyramid_state.latched_base_sl == 56.20
    assert bot._restored_hb_side == "SHORT"

    adapter = SimpleNamespace(
        mock_mode=False,
        is_connected=True,
        fetch_balance=lambda: {"total_equity": 5000.0},
        fetch_positions=lambda: [
            {"symbol": "SOL/USDT:USDT", "side": "SHORT", "contracts": 92.84, "entry_price": 56.6041}
        ],
    )
    recon = SimpleNamespace(is_reconciled=True, reconcile=lambda **kwargs: SimpleNamespace(ok=True))
    _sync_headless_reconciliation(mgr, adapter, recon, "TradingMode.BINANCE_TESTNET", logging.getLogger("test_p416"))
    assert bot.position_side == "SHORT"
    assert bot._peak_favorable_px == 54.40
    assert bot.active_stop_loss == 56.45
    assert bot._pyramid_state is not None
    assert bot._pyramid_state.latched_base_sl == 56.20
    assert bot._restored_hb_side is None


def test_p416_reconcile_resets_restored_state_when_exchange_side_flips_or_flat(tmp_path: Path) -> None:
    bot = _make_dummy_bot("SOL/USDT")
    mgr = SimpleNamespace(bots={"SOL/USDT": bot}, external_positions_notional={})
    hb_path = tmp_path / "crypto_bot_heartbeat.json"
    hb_path.write_text(
        json.dumps(
            {
                "symbols": [
                    {
                        "symbol": "SOL/USDT",
                        "position_side": "SHORT",
                        "position": 50.0,
                        "entry_price": 56.6,
                        "active_stop_loss": 56.2,
                        "peak_favorable_px": 54.4,
                        "latched_base_sl": 56.2,
                        "bars_held": 5,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    restore_runtime_risk_state_from_heartbeat(mgr, hb_path, "TradingMode.BINANCE_TESTNET")
    assert bot._peak_favorable_px == 54.4

    adapter_flat = SimpleNamespace(
        mock_mode=False,
        is_connected=True,
        fetch_balance=lambda: {"total_equity": 5000.0},
        fetch_positions=lambda: [],
    )
    recon = SimpleNamespace(is_reconciled=True, reconcile=lambda **kwargs: SimpleNamespace(ok=True))
    _sync_headless_reconciliation(mgr, adapter_flat, recon, "TradingMode.BINANCE_TESTNET", logging.getLogger("test_p416"))
    assert bot.position_side == "FLAT"
    assert bot._peak_favorable_px == 0.0
    assert bot._pyramid_state is None


def test_p416_statarb_cleans_sub_20_dust_leg_and_excludes_trend_symbols(tmp_path: Path) -> None:
    runner = CrossSectionalStatArbRunner(
        excluded_symbols=["SOL/USDT", "BTC/USDT"],
        state_path=tmp_path / "sa.json",
    )
    assert "SOL/USDT" not in runner.universe
    assert "AVAX/USDT" in runner.universe

    placed: list[dict] = []

    class DummyAdapter:
        mock_mode = False
        is_connected = True

        def fetch_positions(self):
            return [
                {
                    "symbol": "AVAX/USDT:USDT",
                    "side": "LONG",
                    "contracts": 1.0,
                    "entry_price": 5.564,
                    "mark_price": 6.009,
                },
                {
                    "symbol": "SOL/USDT:USDT",
                    "side": "SHORT",
                    "contracts": 92.84,
                    "entry_price": 56.6041,
                    "mark_price": 57.7767,
                },
            ]

        def place_order(self, **kwargs):
            placed.append(kwargs)
            return {"success": True, "order_id": "dust_1", "filled": kwargs.get("amount", 0.0)}

    cuts = runner.check_and_cut_losers(
        adapter=DummyAdapter(),
        recon_svc=None,
        account_equity=5000.0,
        mode_str="BINANCE_TESTNET",
        bot_logger=None,
    )
    assert len(cuts) == 1
    assert cuts[0]["symbol"] == "AVAX/USDT"
    assert cuts[0]["trigger"] == "dust_cleanup"
    assert len(placed) == 1
    assert placed[0]["symbol"] == "AVAX/USDT"
    assert placed[0]["side"] == "SELL"
    assert placed[0]["reduce_only"] is True
