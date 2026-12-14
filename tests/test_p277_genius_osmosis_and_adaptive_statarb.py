"""P277 tests: Genius Pyramid/Osmosis priority, non-PV hydration, adaptive IC StatArb, and StatArb recon exemption."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd


def _synth_ohlcv(bars: int, rets: np.ndarray, base: float = 100.0) -> pd.DataFrame:
    px = base * np.exp(np.cumsum(rets))
    idx = pd.date_range("2026-01-01", periods=bars, freq="4h", tz="UTC")
    return pd.DataFrame(
        {
            "Open": px * 0.999,
            "High": px * 1.005,
            "Low": px * 0.995,
            "Close": px,
            "Volume": np.full(bars, 10000.0),
        },
        index=idx,
    )


def test_p277_adaptive_ic_resid_flips_between_momentum_and_reversal_and_stands_down() -> None:
    from crypto_trading.strategies.cross_sectional_crypto_alpha import (
        CrossSectionalCryptoAlpha,
        CrossSectionalStatArbRunner,
    )

    rng = np.random.default_rng(7)
    n = 120
    # Persistent cross-sectional momentum regime -> positive IC -> winners LONG, losers SHORT
    mom_panel = {
        "BTC/USDT": _synth_ohlcv(n, rng.normal(0.0, 0.004, n)),
        "AAA/USDT": _synth_ohlcv(n, np.full(n, 0.008) + rng.normal(0.0, 0.002, n)),
        "BBB/USDT": _synth_ohlcv(n, np.full(n, 0.002) + rng.normal(0.0, 0.002, n)),
        "CCC/USDT": _synth_ohlcv(n, np.full(n, -0.002) + rng.normal(0.0, 0.002, n)),
        "DDD/USDT": _synth_ohlcv(n, np.full(n, -0.008) + rng.normal(0.0, 0.002, n)),
    }
    eng = CrossSectionalCryptoAlpha(
        alpha_mode="adaptive_ic_resid",
        resid_window=8,
        ic_lookback=20,
        ic_threshold=0.02,
        long_short_quantile=0.25,
    )
    w_mom = eng.compute_target_weights(mom_panel)
    assert w_mom["AAA/USDT"] > 0.0 and w_mom["DDD/USDT"] < 0.0
    assert abs(sum(w_mom.values())) < 1e-3

    # Mean-reverting regime -> negative IC: odd resid_window=5 on 1-bar alternating spikes yields IC=-1.0
    rev_eng = CrossSectionalCryptoAlpha(
        alpha_mode="adaptive_ic_resid",
        resid_window=5,
        ic_lookback=24,
        ic_threshold=0.02,
        long_short_quantile=0.25,
    )
    alt1 = np.array([0.03 if (i % 2 == 0) else -0.03 for i in range(119)], dtype=float)
    rev_panel = {
        "BTC/USDT": _synth_ohlcv(119, np.zeros(119)),
        "AAA/USDT": _synth_ohlcv(119, alt1),
        "BBB/USDT": _synth_ohlcv(119, alt1 * 0.4),
        "CCC/USDT": _synth_ohlcv(119, -alt1 * 0.4),
        "DDD/USDT": _synth_ohlcv(119, -alt1),
    }
    w_rev = rev_eng.compute_target_weights(rev_panel)
    # On bar 118 (even -> +0.03), 4-bar rolling sum is +0.03 > 0 and trailing IC is negative -> reversal shorts AAA and longs DDD
    assert w_rev["AAA/USDT"] < 0.0 and w_rev["DDD/USDT"] > 0.0
    assert abs(sum(w_rev.values())) < 1e-3

    runner = CrossSectionalStatArbRunner(universe=("AAA/USDT", "BBB/USDT", "CCC/USDT", "DDD/USDT"))
    assert runner.engine.alpha_mode == "adaptive_ic_resid"
    assert runner.rebalance_interval_sec == 12.0 * 3600.0
    assert runner.gross_sleeve_pct == 0.35


def test_p277_statarb_runner_unwinds_to_zero_in_chop_regime(tmp_path: Path) -> None:
    from crypto_trading.strategies.cross_sectional_crypto_alpha import CrossSectionalStatArbRunner

    runner = CrossSectionalStatArbRunner(
        universe=("BNB/USDT", "AVAX/USDT", "LTC/USDT", "ARB/USDT"),
        alpha_mode="adaptive_ic_resid",
        state_path=tmp_path / "sa.json",
    )
    runner.engine.ic_threshold = 0.99  # Force noise-standdown 0.0 target weights
    ohlcv = {s: _synth_ohlcv(100, np.zeros(100)) for s in runner.universe}
    adapter = MagicMock()
    adapter.mock_mode = False
    adapter.is_connected = True
    adapter.fetch_ticker.return_value = {"bid": 99.9, "ask": 100.1}
    adapter.fetch_positions.return_value = [
        {"symbol": "BNB/USDT:USDT", "side": "LONG", "contracts": 2.0, "entryPrice": 100.0}
    ]
    adapter.place_order.return_value = {"success": True, "order_id": "UNWIND1", "average": 100.0}
    recon = MagicMock()
    recon.is_ready_for_trading.return_value = True

    w = runner.maybe_rebalance(
        adapter=adapter,
        recon_svc=recon,
        account_equity=5000.0,
        mode_str="BINANCE_TESTNET",
        ohlcv_map=ohlcv,
    )
    assert w is not None and all(v == 0.0 for v in w.values())
    assert adapter.place_order.called
    assert adapter.place_order.call_args.kwargs["side"] == "SELL"
    assert adapter.place_order.call_args.kwargs["reduce_only"] is True


def test_p277_multi_symbol_runner_exempts_statarb_from_unmanaged_external(monkeypatch) -> None:
    from crypto_trading.multi_symbol_runner import MultiSymbolBotManager

    monkeypatch.setenv("CROSS_SECTIONAL_STATARB_ENABLED", "true")
    mgr = MultiSymbolBotManager(symbols=["BTC/USDT", "ETH/USDT"])
    adapter = MagicMock()
    adapter.get_open_positions.return_value = [
        {"symbol": "BNB/USDT:USDT", "side": "LONG", "contracts": 1.0, "markPrice": 450.0},
        {"symbol": "STRANGER/USDT:USDT", "side": "LONG", "contracts": 10.0, "markPrice": 5.0},
    ]
    mgr.set_exchange_adapter(adapter)
    ext = mgr.sync_external_positions(force=True)
    assert "BNB/USDT" not in ext
    assert "STRANGER/USDT" in ext


def test_p277_brain_non_pv_tier_pyramid_osmosis_and_hydration(tmp_path: Path) -> None:
    from worldquant_brain.alpha_factory_v2 import (
        AlphaFactoryV2,
        _dataset_priority_tier,
        get_weighted_region_ring,
    )
    from worldquant_brain.miner_service import hydrate_region_datasets_from_catalog

    assert _dataset_priority_tier("fundamental6") < _dataset_priority_tier("pv1")
    assert _dataset_priority_tier("analyst4") < _dataset_priority_tier("pv1")
    assert _dataset_priority_tier("model176") < _dataset_priority_tier("pv1")

    ring = get_weighted_region_ring()
    assert ring.count("EUR") >= 4 and ring.count("GBR") >= 4 and ring.count("IND") >= 4

    hyd = hydrate_region_datasets_from_catalog("EUR")
    assert "pv1" in hyd and "fundamental_core" not in hyd

    db_p = tmp_path / "vault.db"
    af = AlphaFactoryV2(db_p, batch_size=10)
    with af._connect() as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS brain_daily_submissions "
            "(alpha_id TEXT, submitted_date TEXT, created_at TEXT, submission_type TEXT, region TEXT, delay INTEGER, pyramid_category TEXT)"
        )
        conn.executemany(
            "INSERT INTO brain_daily_submissions VALUES (?, '2026-12-14', '2026-12-14', 'REGULAR', ?, 1, ?)",
            [("a1", "EUR", "pv"), ("a2", "EUR", "pv"), ("a3", "EUR", "analyst"), ("a4", "EUR", "analyst")],
        )
        ranked = af._ucb_rank_datasets(conn, "EUR", ["pv1", "model211", "analyst16", "other1"])
    assert ranked[0] == "analyst16" and ranked[-1] in ("other1", "pv1")

    vault_json = tmp_path / "qualified_alpha_formulas_vault.json"
    vault_json.write_text(
        json.dumps(
            {
                "consultant_reserve": [
                    {"alpha_id": "R1", "region": "USA", "sharpe": 2.2, "expression": "group_rank(capex / cap, subindustry)"}
                ]
            }
        ),
        encoding="utf-8",
    )
    added = af.seed_daily_fast_start(vault_json_path=vault_json)
    assert added >= 10
    with af._connect() as conn:
        res_regs = {
            r[0]
            for r in conn.execute(
                "SELECT DISTINCT region FROM afv2_queue WHERE dataset_id = 'reserve_rescue'"
            ).fetchall()
        }
    assert res_regs == {"USA"}

    # Verify unknown_variable quarantine is strictly region-scoped (EUR ban never bans USA field)
    af.ingest_results([
        {"expression": "rank(capex)", "settings": {"region": "EUR", "simulationMode": "QUICK"}, "success": False, "error": 'unknown variable "capex"'},
    ])
    assert ("EUR", "capex") in af._quarantined_fields
    assert ("USA", "capex") not in af._quarantined_fields
