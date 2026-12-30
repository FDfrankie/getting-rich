"""P67 regression tests: LOCAL_PAPER heartbeat dashboard sync, 2.0x ATR partial TP parity, and Stage 2 vec_avg preservation."""

from __future__ import annotations

import json
import pathlib
from types import SimpleNamespace

import numpy as np
import pandas as pd

from crypto_trading.bot_runner import CryptoTradingBot
from scripts.export_crypto_pnl_to_drive import export_crypto_pnl_to_drive
from worldquant_brain.two_stage_funnel import TwoStageAlphaFunnel, _extract_primary_field


def test_export_crypto_pnl_reads_local_paper_heartbeat(tmp_path: pathlib.Path, monkeypatch):
    monkeypatch.setenv("TRADING_MODE", "LOCAL_PAPER")
    hb_path = tmp_path / "crypto_bot_heartbeat.json"
    hb_path.write_text(
        json.dumps(
            {
                "updated_at_utc": "2026-12-01T15:33:40+00:00",
                "cycle": 2757,
                "trading_mode": "TradingMode.LOCAL_PAPER",
                "initial_equity_usdt": 10000.0,
                "total_equity_usdt": 9923.74,
                "pnl_usdt": -76.26,
                "symbols": [
                    {
                        "symbol": "BTC/USDT",
                        "position_side": "FLAT",
                        "position": 0.0,
                        "entry_price": 0.0,
                        "balance_usdt": 9907.84,
                        "equity_usdt": 9907.84,
                    },
                    {
                        "symbol": "SOL/USDT",
                        "position_side": "SHORT",
                        "position": 57.76,
                        "entry_price": 73.58,
                        "balance_usdt": 9999.15,
                        "equity_usdt": 10015.9,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    out_json = tmp_path / "crypto_pnl_status.json"
    out_md = tmp_path / "CRYPTO_PNL_DASHBOARD.md"
    payload = export_crypto_pnl_to_drive(
        json_path=out_json,
        md_path=out_md,
        db_path=tmp_path / "missing.db",
        heartbeat_path=hb_path,
    )
    ex = payload["exchange"]
    assert ex["trading_mode"] == "LOCAL_PAPER"
    assert ex["total_equity_usdt"] == 9923.74
    assert ex["unrealized_pnl_usdt"] == 16.75
    assert len(ex["open_positions"]) == 1
    assert ex["open_positions"][0]["symbol"] == "SOL/USDT"
    assert ex["open_positions"][0]["side"] == "SHORT"
    assert ex["open_positions"][0]["size"] == 57.76
    md = out_md.read_text(encoding="utf-8")
    assert "SOL/USDT" in md
    assert "9923.74" in md


def _make_stub_ohlcv(price: float, atr_pct: float = 0.01) -> pd.DataFrame:
    idx = pd.date_range("2026-12-01 00:00:00+00:00", periods=100, freq="5min")
    return pd.DataFrame(
        {
            "Open": np.full(100, price),
            "High": np.full(100, price * 1.001),
            "Low": np.full(100, price * 0.999),
            "Close": np.full(100, price),
            "Volume": np.full(100, 1000.0),
            "ATR_PCT": np.full(100, atr_pct),
            "signal": np.zeros(100),
        },
        index=idx,
    )


def _run_partial_tp_case(side: str, tmp_path: pathlib.Path, monkeypatch):
    monkeypatch.setenv("TRADING_MODE", "LOCAL_PAPER")
    monkeypatch.setenv("STATE_DB_PATH", str(tmp_path / f"state_{side}.db"))

    class _DummyStrat:
        preferred_timeframe = "5m"
        partial_tp_atr_mult = 2.0
        sl_atr_mult = 1.6
        tp_atr_mult = 4.2
        hold_until_sl_tp = True
        cost_gated = True

        def __init__(self, target_px: float):
            self.target_px = target_px

        def generate_signals(self, df: pd.DataFrame, btc_df=None) -> pd.DataFrame:
            out = df.copy()
            out["signal"] = 0.0
            out["ATR_PCT"] = 0.01
            out["ATR"] = 100.0 * 0.01
            return out

    bot = CryptoTradingBot(symbol="BTC/USDT", strategy=_DummyStrat(102.5), exec_timeframe="5m")
    bot.strategy_execution_mode = "DISCRETE"
    bot.position_side = side
    bot.position = 1.0
    bot.entry_price = 100.0
    bot.entry_fee_usdt = 0.04
    bot.active_stop_loss = 98.4 if side == "LONG" else 101.6
    bot.active_take_profit = 104.2 if side == "LONG" else 95.8
    bot.partial_tp_taken = False

    exec_orders: list[dict] = []
    bot.execute_order = lambda s, amt, px, reason="", reduce_only=False, prefer_maker=True, **kwargs: exec_orders.append(
        {"side": s, "amount": amt, "price": px, "reason": reason, "reduce_only": reduce_only, "prefer_maker": prefer_maker}
    )

    trigger_px = 102.2 if side == "LONG" else 97.8
    df_exec = _make_stub_ohlcv(trigger_px, atr_pct=0.01)
    df_high = _make_stub_ohlcv(trigger_px, atr_pct=0.01)

    bot.loader = SimpleNamespace(
        fetch_ohlcv_result=lambda limit=1000, timeframe="5m", allow_synthetic=False, allow_cache=False: SimpleNamespace(
            is_synthetic=False,
            source=SimpleNamespace(value="EXCHANGE"),
            df=(df_exec if timeframe == "5m" else df_high),
        )
    )
    bot.regime_filter = SimpleNamespace(
        detect_regime=lambda d: {"regime": side, "sizing_multiplier": 1.0},
        filter_micro_signal=lambda s, r: s,
    )

    bot.step()
    assert len(exec_orders) == 1
    assert exec_orders[0]["reduce_only"] is True
    assert exec_orders[0]["prefer_maker"] is True
    assert abs(exec_orders[0]["amount"] - 0.5) < 1e-9
    assert "分批止盈 50%" in exec_orders[0]["reason"]
    assert bot.partial_tp_taken is True
    if side == "LONG":
        assert bot.active_stop_loss >= 100.0 * 1.0006 - 1e-9
    else:
        assert bot.active_stop_loss <= 100.0 * 0.9994 + 1e-9


def test_bot_runner_partial_tp_long_and_short(tmp_path: pathlib.Path, monkeypatch):
    _run_partial_tp_case("LONG", tmp_path, monkeypatch)
    _run_partial_tp_case("SHORT", tmp_path, monkeypatch)


def test_two_stage_funnel_preserves_vec_avg_for_event_fields(tmp_path: pathlib.Path):
    expr1 = "rank(ts_decay_linear(ts_backfill(vec_avg(nws18_sent_a), 5), 10))"
    expr2 = "rank(ts_decay_linear(ts_backfill(vec_avg(nws18_sent_b), 5), 10))"
    f1 = _extract_primary_field(expr1)
    f2 = _extract_primary_field(expr2)
    assert f1 == "vec_avg(nws18_sent_a)"
    assert f2 == "vec_avg(nws18_sent_b)"

    funnel = TwoStageAlphaFunnel(db_path=tmp_path / "funnel.db")
    funnel._strong_fields["news18"] = {f1: 1.15}
    added = funnel._maybe_enqueue_pairwise_synergy("news18", f2, 1.25)
    assert added == 3
    queued = [item["expression"] for item in funnel._session_refinement_queue]
    assert all("ts_backfill(vec_avg(nws18_sent_" in ex for ex in queued)
    assert all("ts_backfill(nws18_" not in ex for ex in queued)
