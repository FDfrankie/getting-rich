from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from crypto_trading.bot_runner import CryptoTradingBot
from crypto_trading.continuous_rebalance_engine import (
    ContinuousRebalanceConfig,
    _compute_atr_pct,
    backtest_continuous_target_weight,
)
from crypto_trading.order_manager import OrderState
from crypto_trading.strategies.vol_squeeze_funding_strategy import VolSqueezeFundingStrategy
from crypto_trading.strategies.vol_target_tsmom_strategy import VolTargetTSMOMStrategy
from notifications import line_bot_handler
from quant_core.srm_maintenance import run_srm_maintenance
from worldquant_brain.consultant_rules import order_candidates_cluster_ladder
from worldquant_brain.fastexpr_linter import lint_fastexpr


def _make_stub_bot(tmp_path: Path, *, mode: str = "CONTINUOUS_REBALANCE_MAKER") -> CryptoTradingBot:
    bot = object.__new__(CryptoTradingBot)
    bot.symbol = "ETH/USDT"
    bot.timeframe = "4h"
    bot.position_side = "FLAT"
    bot.position = 0.0
    bot.entry_price = 0.0
    bot.entry_fee_usdt = 0.0
    bot.balance_usdt = 1000.0
    bot.active_stop_loss = 0.0
    bot.active_take_profit = 0.0
    bot.partial_tp_taken = False
    bot._bars_held = 0
    bot._entry_bar_ts = None
    bot._last_bar_ts = None
    bot._peak_favorable_px = 0.0
    bot.strategy_execution_mode = mode
    bot.max_stop_loss_pct = 0.015
    bot.strategy = MagicMock()
    bot.strategy.max_stop_loss_pct = 0.015
    bot.order_manager = MagicMock()
    bot.risk_manager = MagicMock()
    bot.sync = MagicMock()
    bot.sync.has_order.return_value = False
    bot.log = MagicMock()
    bot._compute_order_fee = lambda notional, order_type="limit", post_only=True: float(notional) * 0.0002
    bot._reset_flat_state = lambda: setattr(bot, "position_side", "FLAT")
    bot._record_close_state = lambda side: None
    return bot


def test_p506_bars_held_reconciles_from_entry_bar_ts() -> None:
    src = Path(__file__).resolve().parents[1] / "crypto_trading" / "bot_runner.py"
    code = src.read_text(encoding="utf-8")
    assert "_elapsed_bars = int(max(0.0, (_c_dt - _e_dt).total_seconds()) // _tf_sec)" in code
    assert "if _elapsed_bars > int(self._bars_held or 0):" in code
    assert "self._bars_held = _elapsed_bars" in code


def test_p507_wal_high_alert_triggers_at_32mb(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    rt_dir = tmp_path / "runtime"
    state_dir.mkdir()
    rt_dir.mkdir()
    db_path = state_dir / "alpha_vault.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE t (x BLOB)")
    conn.execute("INSERT INTO t VALUES (?)", (b"a" * 1024,))
    conn.commit()
    reader = sqlite3.connect(str(db_path))
    reader.execute("BEGIN")
    reader.execute("SELECT count(*) FROM t").fetchone()
    conn.execute("INSERT INTO t VALUES (?)", (b"b" * (34 * 1024 * 1024),))
    conn.commit()
    try:
        res = run_srm_maintenance(state_dir=state_dir, runtime_dir=rt_dir, wal_warn_mb=32.0)
    finally:
        reader.close()
        conn.close()
    assert res["ok"] is False
    assert any(a.startswith("WAL_HIGH:alpha_vault.db:") for a in res["alerts"])
    assert res["databases"]["alpha_vault.db"]["wal_after_mb"] >= 32.0


def test_p507_line_exchange_vs_local_pnl_split_and_p508_num_or(monkeypatch, tmp_path: Path) -> None:
    dp = tmp_path / "data_persistence"
    dp.mkdir(parents=True, exist_ok=True)
    (dp / "crypto_pnl_status.json").write_text(
        json.dumps(
            {
                "exchange": {
                    "total_equity_usdt": 5000.0,
                    "free_usdt": 4000.0,
                    "unrealized_pnl_usdt": 10.0,
                    "positions": [],
                    "exchange_income": {
                        "records_count": "12",
                        "net_income_usdt": "nan",
                        "commission_usdt": "-1.25",
                        "funding_fee_usdt": "inf",
                    },
                },
                "sqlite": {
                    "realized_pnl_usdt": "bad_num",
                    "total_closes": 4,
                    "win_rate_pct": 50.0,
                    "total_fees_usdt": True,
                },
            }
        ),
        encoding="utf-8",
    )
    (dp / "crypto_bot_heartbeat.json").write_text(
        json.dumps({"cycle": 10, "initial_equity_usdt": 4900.0}),
        encoding="utf-8",
    )
    (dp / "brain_pending_status.json").write_text(
        json.dumps({"pool_counts": {}, "pending_alphas": []}),
        encoding="utf-8",
    )
    monkeypatch.setattr(line_bot_handler, "fetch_brain_earnings_summary", lambda **kw: {})
    monkeypatch.setattr(line_bot_handler, "_load_brain_cookies_into_session", lambda sd: None)
    text = line_bot_handler._build_profit_report(root=tmp_path, state_dir=tmp_path)
    assert "交易所近 12 筆" in text
    assert "本地記帳淨損益：+0.00 USDT" in text
    assert "手續費 1.25" in text
    assert "資費 +0.00" in text
    assert "手續費 0.00" in text
    assert "nan" not in text.lower()
    assert "inf" not in text.lower()


def test_p512_partially_filled_canceled_order_books_increment_without_double_booking(tmp_path: Path) -> None:
    bot = _make_stub_bot(tmp_path, mode="MAKER_ENTRY_TAKER_SL")
    pend = {
        "client_order_id": "CID-1",
        "exchange_order_id": "OID-1",
        "side": "BUY",
        "price": 2000.0,
        "amount": 1.0,
        "reduce_only": False,
        "reason": "Maker Entry",
    }
    remote = {"status": "canceled", "filled": 0.4, "average": 2000.0, "id": "OID-1", "side": "BUY"}
    handled, skip_bar = bot._apply_remote_pending_order_status(pend, remote, cid="CID-1", ex_oid="OID-1")
    assert handled is True
    assert skip_bar is False
    assert bot.position_side == "LONG"
    assert abs(bot.position - 0.4) < 1e-9
    assert abs(bot.entry_price - 2000.0) < 1e-9
    assert bot.active_stop_loss > 0.0
    bot.order_manager.update_order_state.assert_called_once_with("CID-1", OrderState.CANCELLED, exchange_order_id="OID-1")
    bot.sync.record_order.assert_called_once()
    assert bot.sync.record_order.call_args.kwargs["status"] == "PARTIALLY_FILLED"
    assert abs(bot.sync.record_order.call_args.kwargs["amount"] - 0.4) < 1e-9

    bot.sync.reset_mock()
    bot.sync.has_order.return_value = True
    bot.pending_limit_order = dict(pend)
    bot._apply_remote_pending_order_status(pend, remote, cid="CID-1", ex_oid="OID-1")
    assert abs(bot.position - 0.4) < 1e-9
    bot.sync.record_order.assert_not_called()


def test_p512_continuous_engine_fixed_entry_cooldown_and_wilder_atr() -> None:
    idx = pd.date_range("2025-01-01", periods=100, freq="4h", tz="UTC")
    closes = np.concatenate([
        np.full(20, 100.0),
        np.array([100.0, 120.0, 120.0, 80.0, 80.0, 80.0, 80.0]),
        np.full(73, 100.0),
    ])
    df = pd.DataFrame(
        {"Open": closes, "High": closes * 1.01, "Low": closes * 0.99, "Close": closes, "Volume": np.full(100, 1000.0)},
        index=idx,
    )
    atr_pct = _compute_atr_pct(df, span=14)
    assert np.isfinite(atr_pct).all()

    class _AlwaysLong:
        def generate_signals(self, frame: pd.DataFrame, btc_df=None):
            out = frame.copy()
            out["signal"] = 1.0
            return out

    cfg_cd0 = ContinuousRebalanceConfig(emergency_atr_mult=2.0, emergency_exit_cooldown_bars=0)
    cfg_cd2 = ContinuousRebalanceConfig(emergency_atr_mult=2.0, emergency_exit_cooldown_bars=2)
    r0 = backtest_continuous_target_weight(df, _AlwaysLong(), config=cfg_cd0)
    r2 = backtest_continuous_target_weight(df, _AlwaysLong(), config=cfg_cd2)
    assert r0["ok"] is True and r2["ok"] is True
    assert r0["emergency_exits"] >= 1
    assert r2["rebalance_count"] <= r0["rebalance_count"]

    vsf_sig = VolSqueezeFundingStrategy(timeframe="4h").generate_signals(df)
    vt_sig = VolTargetTSMOMStrategy().generate_signals(df)
    assert "ATR_PCT" in vt_sig.columns
    assert "signal" in vsf_sig.columns


def test_p512_fe22_blocks_bare_inventory_but_allows_valid_field() -> None:
    bad = lint_fastexpr(
        "ts_delta(inventory, 63)",
        settings={"region": "USA", "delay": 1, "decay": 4, "neutralization": "SUBINDUSTRY"},
        consultant_mode=True,
    )
    assert "FE22" in bad["rules_triggered"]

    good = lint_fastexpr(
        "group_zscore(ts_av_diff(ts_backfill(fnd90_game_inventory_days, 60), 63), industry)",
        settings={"region": "IND", "delay": 1, "decay": 4, "neutralization": "SUBINDUSTRY"},
        consultant_mode=True,
    )
    assert "FE22" not in good["rules_triggered"]

    seeds_p = Path(__file__).resolve().parents[1] / "data_persistence" / "kb_runtime_seeds.json"
    seeds_data = json.loads(seeds_p.read_text(encoding="utf-8"))
    import re
    pat = re.compile(r"\binventory\b", re.I)
    assert not any(pat.search(str(s.get("expression") or "")) for s in seeds_data["seeds"])
    assert seeds_data["usa_d0_seed_count"] >= 15


def test_p512_cluster_ladder_boosts_telemetry_missing_themes() -> None:
    cands = [
        {
            "alpha_id": "A_D1_OTHER",
            "region": "USA",
            "delay": 1,
            "category": "model",
            "expression": "rank(mdl1_score)",
            "sharpe": 2.1,
            "fitness": 1.6,
            "turnover": 0.12,
            "margin": 0.0012,
        },
        {
            "alpha_id": "B_D0_PV_GAP",
            "region": "USA",
            "delay": 0,
            "category": "pv",
            "expression": "group_rank(close - vwap, subindustry)",
            "sharpe": 2.75,
            "fitness": 1.65,
            "turnover": 0.18,
            "margin": 0.0010,
        },
    ]
    tel = {"pyramid_missing_themes": ["USA D0 pv"], "next_goal": {"need_alphas": 7, "need_regions": 0}}
    ordered = order_candidates_cluster_ladder(cands, telemetry=tel, require_value_factor=False)
    assert ordered[0]["alpha_id"] == "B_D0_PV_GAP"
    assert ordered[0].get("p512_pyramid_gap_hit") is True
