from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from crypto_trading.bot_runner import CryptoTradingBot, _build_strategy_for_profile_name
from crypto_trading.chart_patterns import compute_trader_chart_features
from crypto_trading.indicator_library import add_indicators
from crypto_trading.strategies.cross_sectional_crypto_alpha import CrossSectionalCryptoAlpha
from crypto_trading.strategies.donchian_trend_4h_strategy import DonchianTrend4hStrategy
from crypto_trading.strategies.fib_condprob_kline_strategy import FibCondProbKLineStrategy
from worldquant_brain.multi_sim_client import fetch_dataset_fields, simulate_multi_alpha
from worldquant_brain.two_stage_funnel import TwoStageAlphaFunnel


def _synthetic_ohlcv(n: int = 160, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp("2026-01-01T00:00:00Z")
    idx = pd.date_range(t0, periods=n, freq="1h")
    # Uptrend wave + pullback + breakout structure so pivots/trendlines/S-R trigger naturally
    base = 100.0 + np.linspace(0.0, 12.0, n) + 3.0 * np.sin(np.linspace(0.0, 6.0 * np.pi, n)) + rng.normal(0.0, 0.35, n)
    close = np.maximum(10.0, base)
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    high = np.maximum(open_, close) + np.abs(rng.normal(0.6, 0.2, n))
    low = np.minimum(open_, close) - np.abs(rng.normal(0.6, 0.2, n))
    vol = rng.uniform(500.0, 2000.0, n)
    return pd.DataFrame(
        {
            "OpenTime": (idx.astype("int64") // 10**6),
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": vol,
        },
        index=idx,
    )


def test_chart_patterns_strictly_causal_and_detects_trader_structures() -> None:
    df = _synthetic_ohlcv(140)
    full = compute_trader_chart_features(df)
    cutoff = 110
    mutated = df.copy()
    mutated.iloc[cutoff:, mutated.columns.get_loc("Close")] *= 2.5
    mutated.iloc[cutoff:, mutated.columns.get_loc("High")] *= 2.5
    mutated.iloc[cutoff:, mutated.columns.get_loc("Low")] *= 2.5
    part = compute_trader_chart_features(mutated)

    # Strict causality: mutating future bars >= cutoff must NEVER alter features at < cutoff
    for col in full.columns:
        s1 = full[col].iloc[:cutoff]
        s2 = part[col].iloc[:cutoff]
        if s1.dtype.kind == "b":
            assert bool((s1 == s2).all()), f"Future leakage in boolean column {col}"
        else:
            np.testing.assert_allclose(s1.to_numpy(dtype=float), s2.to_numpy(dtype=float), equal_nan=True)

    # Confirm key trader drawing outputs populated cleanly
    assert np.isfinite(full["fib_618_px"].iloc[-1])
    assert np.isfinite(full["fib_ext_1618_long"].iloc[-1])
    assert full["sr_support"].notna().sum() > 20
    assert full["sr_resistance"].notna().sum() > 20


def test_indicator_library_vpoc_avwap_and_supertrend_fixed() -> None:
    df = _synthetic_ohlcv(120)
    ind = add_indicators(df)
    assert ind["anchored_vwap_60"].notna().sum() > 50
    assert ind["vpoc_60"].notna().sum() > 50
    valid_vpoc = ind["vpoc_60"].dropna()
    assert bool((valid_vpoc >= df["Low"].min() - 1e-6).all())
    assert bool((valid_vpoc <= df["High"].max() + 1e-6).all())
    assert set(ind["supertrend_dir"].dropna().unique()).issubset({-1.0, 1.0})


def test_strategy_contracts_maker_fees_pyramider_flag_and_statarb_neutrality() -> None:
    rl = _build_strategy_for_profile_name("condprob_1m")
    assert abs(rl.fee_roundtrip - 0.0004) < 1e-9
    assert rl.max_hold_bars >= 96

    fib = FibCondProbKLineStrategy(timeframe="5m")
    assert fib.enable_crash_short_pyramider is False
    cta = DonchianTrend4hStrategy(timeframe="4h")
    assert cta.enable_crash_short_pyramider is True

    df = _synthetic_ohlcv(120)
    sig_fib = fib.generate_signals(df)
    for col in ("ATR", "meta_prob", "expected_edge", "chart_confluence_long", "fib_ext_1272_long"):
        assert col in sig_fib.columns

    # StatArb fib_trend_invvol preserves dollar neutrality after clipping
    eng = CrossSectionalCryptoAlpha(alpha_mode="fib_trend_invvol", max_weight_per_asset=0.10)
    ohlcv_map = {f"SYM{i}/USDT": _synthetic_ohlcv(80, seed=10 + i) for i in range(6)}
    weights = eng.compute_target_weights(ohlcv_map)
    assert len(weights) == 6
    if any(abs(w) > 0 for w in weights.values()):
        assert abs(sum(weights.values())) < 1e-3


def test_pending_limit_order_respects_ttl_instead_of_immediate_cancel(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("STATE_DB_PATH", str(tmp_path / "ttl_state.db"))
    cancel_calls: list[str] = []
    adapter = SimpleNamespace(
        is_connected=True,
        mock_mode=False,
        fetch_order=lambda oid, sym: {"id": oid, "symbol": sym, "status": "open", "filled": 0.0},
        cancel_order=lambda order_id=None, symbol=None, client_order_id=None: cancel_calls.append(str(order_id)) or {"success": True},
    )
    bot = CryptoTradingBot(symbol="APT/USDT", exec_timeframe="5m", exchange_adapter=adapter, execution_mode="BINANCE_TESTNET")
    bot.pending_limit_order = {
        "client_order_id": "cid_fresh_ttl",
        "exchange_order_id": "ex_fresh_ttl",
        "side": "BUY",
        "amount": 10.0,
        "limit_price": 4.2,
        "state": "ACKNOWLEDGED",
        "limit_timeout_minutes": 30.0,
        "created_at": (datetime.now(timezone.utc) - timedelta(seconds=60)).isoformat(),
    }
    skip = bot._reconcile_pending_limit_order()
    assert skip is True
    assert cancel_calls == []
    assert bot.pending_limit_order is not None


def test_brain_probe_propagation_alphas0_sort_and_funnel_burn_fixes(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("BRAIN_CONSULTANT_MODE", "true")
    # 1. fetch_dataset_fields sorts Alphas=0 free fields to the front
    class _Sess:
        def request(self, method, url, **kwargs):
            r = MagicMock()
            r.status_code = 200
            r.content = b"{}"
            r.json.return_value = {
                "results": [
                    {"id": "crowded_f", "type": "MATRIX", "coverage": 0.99, "alphaCount": 500},
                    {"id": "free_f", "type": "MATRIX", "coverage": 0.85, "alphaCount": 0},
                ]
            }
            return r

    c = SimpleNamespace(offline_mode=False, is_authenticated=True, BASE_URL="https://api.worldquantbrain.com", timeout=10.0, session=_Sess())
    flds = fetch_dataset_fields(c, "model26", limit=10)
    assert flds[0] == "free_f"

    # 2. simulate_multi_alpha propagates probe metadata
    class _SimSess:
        def request(self, method, url, **kwargs):
            r = MagicMock()
            r.text = ""
            if method == "POST":
                r.status_code = 201
                r.headers = {"Location": "https://api.worldquantbrain.com/simulations/parent1"}
                r.content = b""
                return r
            if url.endswith("/parent1"):
                r.status_code = 200
                r.headers = {}
                r.content = b'{"status":"COMPLETE","children":["ch1","ch2"]}'
                r.json.return_value = {"status": "COMPLETE", "children": ["ch1", "ch2"]}
                return r
            if url.endswith("/ch1") or url.endswith("/ch2"):
                r.status_code = 200
                r.headers = {}
                r.content = b'{"status":"COMPLETE","alpha":"A1"}'
                r.json.return_value = {"status": "COMPLETE", "alpha": "A1"}
                return r
            r.status_code = 200
            r.headers = {}
            r.content = b'{"is":{"sharpe":2.1,"fitness":1.3,"turnover":0.15,"margin":0.0012,"checks":[]}}'
            r.json.return_value = {"is": {"sharpe": 2.1, "fitness": 1.3, "turnover": 0.15, "margin": 0.0012, "checks": []}}
            return r

    sim_client = SimpleNamespace(offline_mode=False, is_authenticated=True, BASE_URL="https://api.worldquantbrain.com", timeout=10.0, session=_SimSess())
    sim_out = simulate_multi_alpha(
        sim_client,
        [
            {"expression": "rank(close)", "settings": {"region": "USA"}, "stage": "STAGE1", "dataset_id": "model26", "probe": "p151_probe"},
            {"expression": "rank(open)", "settings": {"region": "USA"}, "stage": "STAGE1", "dataset_id": "model26", "probe": "p151_probe_2"},
        ],
        poll_interval=0.01,
    )
    assert sim_out[0]["probe"] == "p151_probe"

    # 3. release_unsimulated_items frees funnel_tried + KOR/TWN negative flip blocked
    funnel = TwoStageAlphaFunnel(db_path=tmp_path / "f_p151.db", base_settings={"region": "KOR", "delay": 1, "universe": "TOP600"})
    items = funnel.next_batch({"model26": [f"mdl_{i}" for i in range(6)], "other176": [f"oth_{i}" for i in range(6)]}, batch_size=6)
    assert len(items) == 6
    released = funnel.release_unsimulated_items(items[3:])
    assert released == 3
    kor_flip = funnel._enqueue_immediate_refinement(
        {"expression": "rank(mdl_1)", "sharpe": -1.60, "fitness": -1.10, "turnover": 0.20, "settings": {"region": "KOR", "delay": 1}},
        "NEG_SHARPE",
    )
    assert kor_flip == 0


def test_p152_country_group_purge_index_structural_brackets_and_trendline_trail(tmp_path: Path, monkeypatch) -> None:
    import sqlite3
    from worldquant_brain.local_cs_screener import infer_panel_groups
    from crypto_trading.order_manager import OrderManager
    from crypto_trading.strategies.cross_sectional_crypto_alpha import CrossSectionalStatArbRunner

    # 1. infer_panel_groups provides real country mapping for COUNTRY neutralization
    grp = infer_panel_groups(["AAPL", "7203.T", "AZN.L", "SAP.DE", "2330.TW", "005930.KS", "0700.HK", "600519.SS"])
    assert list(grp["country"]) == ["USA", "JPN", "GBR", "DEU", "TWN", "KOR", "HKG", "CHN"]

    # 2. purge_false_failures indexes funnel_reference_db & removes NULL/absent rows cleanly via NOT EXISTS
    f_db = tmp_path / "purge_p152.db"
    f = TwoStageAlphaFunnel(db_path=f_db)
    with sqlite3.connect(str(f_db)) as conn:
        conn.execute(
            "INSERT INTO funnel_tried VALUES ('h_keep', 'rank(close)', '{}', 'STAGE1', 'pv1', '2026-12-10')"
        )
        conn.execute(
            "INSERT INTO funnel_tried VALUES ('h_drop', 'rank(open)', '{}', 'STAGE1', 'pv1', '2026-12-10')"
        )
        conn.execute(
            "INSERT INTO funnel_reference_db (sim_hash, expression, skeleton, settings_json, outcome, reason, sharpe, updated_at) "
            "VALUES ('h_keep', 'rank(close)', 'rank(close)', '{}', 'PASSED', 'OK', 2.0, '2026-12-10')"
        )
        conn.commit()
    p_res = f.purge_false_failures()
    assert p_res["before_tried"] == 2 and p_res["after_tried"] == 1

    # 3. Structural chart SL/TP + trendline trailing lock on CryptoTradingBot
    monkeypatch.setenv("STATE_DB_PATH", str(tmp_path / "st_p152.db"))
    bot = CryptoTradingBot(symbol="ETH/USDT", exec_timeframe="5m")
    bot.position_side = "LONG"
    bot.position = 1.0
    bot.entry_price = 2000.0
    bot.active_stop_loss = 1950.0  # wider initial 2.5*ATR
    bot.active_take_profit = 2070.0
    chart_row = {
        "sr_support": 1978.0,
        "tl_up_support": 1982.0,
        "fib_ext_1272_long": 2110.0,
        "fib_ext_1618_long": 2150.0,
    }
    bot.apply_structural_chart_brackets("LONG", 2000.0, 20.0, chart_row)
    # SL tightened right below rising trendline support 1982 - 0.25*20 = 1977.0 (> 1950.0)
    assert bot.active_stop_loss == 1977.0
    # TP extended to Fib 1.272 extension 2110.0 (>= 1.8 R:R)
    assert bot.active_take_profit == 2110.0

    # Trendline trailing lock raises SL when price advances >= 1.0*ATR above entry
    bot.ratchet_trendline_stop("LONG", 2040.0, 20.0, {"tl_up_support": 2015.0})
    assert bot.active_stop_loss == 2010.0

    # 4. CrossSectionalStatArbRunner accepts OrderManager cleanly
    om = OrderManager(db_path=str(tmp_path / "sa_om.db"))
    runner = CrossSectionalStatArbRunner(order_manager=om, state_path=tmp_path / "sa_st.json")
    assert runner.order_manager is om

