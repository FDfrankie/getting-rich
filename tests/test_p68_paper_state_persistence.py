"""P68 tests: LOCAL_PAPER state snapshot & restart recovery."""

from __future__ import annotations

import json
import pathlib
from types import SimpleNamespace

from scripts.headless_crypto_bot import build_pnl_snapshot, restore_paper_state_from_heartbeat


def _make_stub_manager(bots: dict[str, SimpleNamespace]):
    def _summary():
        rows = []
        for sym, b in bots.items():
            if b.position_side == "LONG" and b.entry_price > 0:
                eq = b.balance_usdt + (b.last_price - b.entry_price) * b.position
            elif b.position_side == "SHORT" and b.entry_price > 0:
                eq = b.balance_usdt + (b.entry_price - b.last_price) * b.position
            else:
                eq = b.balance_usdt
            rows.append(
                {
                    "symbol": sym,
                    "position_side": b.position_side,
                    "position": b.position,
                    "entry_price": b.entry_price,
                    "balance_usdt": b.balance_usdt,
                    "equity_usdt": eq,
                }
            )
        return rows

    return SimpleNamespace(bots=bots, status_summary=_summary)


def test_local_paper_snapshot_and_restore_round_trip(tmp_path: pathlib.Path):
    orig_bots = {
        "BTC/USDT": SimpleNamespace(
            balance_usdt=9907.84,
            position_side="FLAT",
            position=0.0,
            entry_price=0.0,
            last_price=61000.0,
            active_stop_loss=0.0,
            active_take_profit=0.0,
            entry_fee_usdt=0.0,
            partial_tp_taken=False,
        ),
        "SOL/USDT": SimpleNamespace(
            balance_usdt=9999.15,
            position_side="SHORT",
            position=57.76,
            entry_price=73.58,
            last_price=73.25,
            active_stop_loss=73.53,
            active_take_profit=71.20,
            entry_fee_usdt=0.85,
            partial_tp_taken=True,
        ),
    }
    snap = build_pnl_snapshot(
        _make_stub_manager(orig_bots),
        initial_total_equity=10000.0,
        cycle=42,
        trading_mode="TradingMode.LOCAL_PAPER",
    )
    hb_path = tmp_path / "crypto_bot_heartbeat.json"
    hb_path.write_text(json.dumps(snap), encoding="utf-8")

    # Simulate fresh process restart with clean 10000.0 / FLAT state
    fresh_bots = {
        "BTC/USDT": SimpleNamespace(
            balance_usdt=10000.0,
            position_side="FLAT",
            position=0.0,
            entry_price=0.0,
            active_stop_loss=0.0,
            active_take_profit=0.0,
            entry_fee_usdt=0.0,
            partial_tp_taken=False,
        ),
        "SOL/USDT": SimpleNamespace(
            balance_usdt=10000.0,
            position_side="FLAT",
            position=0.0,
            entry_price=0.0,
            active_stop_loss=0.0,
            active_take_profit=0.0,
            entry_fee_usdt=0.0,
            partial_tp_taken=False,
        ),
    }
    restored_init = restore_paper_state_from_heartbeat(
        _make_stub_manager(fresh_bots),
        hb_path,
        "TradingMode.LOCAL_PAPER",
    )
    assert restored_init == 10000.0
    assert fresh_bots["BTC/USDT"].balance_usdt == 9907.84
    assert fresh_bots["BTC/USDT"].position_side == "FLAT"

    sol = fresh_bots["SOL/USDT"]
    assert sol.balance_usdt == 9999.15
    assert sol.position_side == "SHORT"
    assert abs(sol.position - 57.76) < 1e-9
    assert abs(sol.entry_price - 73.58) < 1e-9
    assert abs(sol.active_stop_loss - 73.53) < 1e-4
    assert abs(sol.active_take_profit - 71.20) < 1e-4
    assert abs(sol.entry_fee_usdt - 0.85) < 1e-4
    assert sol.partial_tp_taken is True
