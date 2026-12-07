"""Regression tests for P124 crypto profitability/safety & BRAIN Alpha efficiency upgrades."""
from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from crypto_trading.bitunix_client import BitunixClient
from crypto_trading.multi_symbol_runner import MultiSymbolBotManager
from crypto_trading.strategies.conditional_prob_rl_strategy import ConditionalProbRLStrategy
from worldquant_brain.consultant_rules import CONSULTANT_REGION_PROFILES
from worldquant_brain.fastexpr_linter import lint_fastexpr
from worldquant_brain.local_cs_screener import is_price_volume_only
from worldquant_brain.reserve_retest_engine import ReserveRetestEngine
from worldquant_brain.two_stage_funnel import (
    GOLD_UNUSED_OP_PROBES,
    TwoStageAlphaFunnel,
    _extract_primary_field,
    contains_locked_above_gold_operator,
)


class CryptoAndBrainEfficiencyP124Tests(unittest.TestCase):
    def test_multi_symbol_step_all_open_position_no_mark_prices_nameerror(self) -> None:
        mgr = MultiSymbolBotManager(
            symbols=["SOL/USDT"],
            secondary_profiles=[{"symbol": "ETH/USDT", "timeframe": "4h", "strategy": "cta_trend_4h"}],
        )
        for sym, bot in mgr.bots.items():
            bot.position_side = "LONG"
            bot.position = 1.0
            bot.entry_price = 100.0
            bot.last_price = 101.0
            bot.balance_usdt = 10000.0
            bot.step = MagicMock(return_value=None)  # type: ignore[method-assign]
        res = mgr.step_all(mark_prices={"SOL/USDT": 102.0, "ETH/USDT": 1500.0})
        self.assertTrue(res["SOL/USDT"]["ok"], res["SOL/USDT"])
        self.assertTrue(res["ETH/USDT@4h:cta_trend_4h"]["ok"], res["ETH/USDT@4h:cta_trend_4h"])
        res_none = mgr.step_all()
        self.assertTrue(res_none["SOL/USDT"]["ok"], res_none["SOL/USDT"])

    def test_active_positions_notional_preserves_gross_on_opposing_slots(self) -> None:
        mgr = MultiSymbolBotManager(
            symbols=["ETH/USDT"],
            secondary_profiles=[{"symbol": "ETH/USDT", "timeframe": "4h", "strategy": "cta_trend_4h"}],
        )
        b1 = mgr.bots["ETH/USDT"]
        b1.position_side = "LONG"
        b1.position = 2.0
        b1.entry_price = 1500.0
        b2 = mgr.bots["ETH/USDT@4h:cta_trend_4h"]
        b2.position_side = "SHORT"
        b2.position = 1.5
        b2.entry_price = 1500.0
        notional = mgr.active_positions_notional(mark_prices={"ETH/USDT": 1500.0})
        self.assertAlmostEqual(abs(notional["ETH/USDT"]), 5250.0, places=2)

    def test_bitunix_client_has_signed_helpers_and_fetch_order(self) -> None:
        bc = BitunixClient(api_key="", api_secret="")
        self.assertTrue(hasattr(bc, "_signed_get"))
        self.assertTrue(hasattr(bc, "_signed_post"))
        self.assertTrue(hasattr(bc, "fetch_order"))
        self.assertTrue(bc.set_leverage("BTC/USDT", 5)["success"])
        self.assertEqual(bc.fetch_open_orders("BTC/USDT"), [])
        self.assertEqual(bc.fetch_order("ord1", "BTC/USDT")["status"], "open")

    def test_condprob_rl_defaults_and_edge_meta_outputs(self) -> None:
        strat = ConditionalProbRLStrategy(timeframe="3m")
        self.assertTrue(strat.hold_until_sl_tp)
        self.assertTrue(strat.bypass_external_regime_filter)
        self.assertAlmostEqual(strat.partial_tp_atr_mult, 2.0)
        self.assertAlmostEqual(strat.fee_roundtrip, 0.0008)
        rng = np.random.default_rng(9)
        rets = rng.normal(0.0002, 0.005, size=240)
        close = 100.0 * np.cumprod(1.0 + rets)
        df = pd.DataFrame({
            "Open": np.r_[close[0], close[:-1]],
            "High": close * 1.004,
            "Low": close * 0.996,
            "Close": close,
            "Volume": rng.uniform(100, 500, size=240),
        })
        out = strat.generate_signals(df)
        self.assertIn("expected_edge", out.columns)
        self.assertIn("meta_prob", out.columns)
        self.assertTrue(np.all(np.isfinite(out["expected_edge"].to_numpy())))
        self.assertTrue(np.all(np.isfinite(out["meta_prob"].to_numpy())))

    def test_reconcile_pending_limit_order_fill_monitors_sl(self) -> None:
        from crypto_trading.bot_runner import CryptoTradingBot

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            bot = CryptoTradingBot(symbol="BTC/USDT", exec_timeframe="5m")
            bot.pending_limit_order = {
                "client_order_id": "cid-1",
                "exchange_order_id": "ex-1",
                "side": "BUY",
                "amount": 0.25,
                "price": 50000.0,
                "reduce_only": False,
                "state": "ACKNOWLEDGED",
            }
            bot.exchange_adapter = SimpleNamespace(
                fetch_order=lambda oid, sym: {"status": "filled", "filled": 0.25, "average": 50000.0},
            )
            skip = bot._reconcile_pending_limit_order()
            self.assertFalse(skip)
            self.assertIsNone(bot.pending_limit_order)
            self.assertEqual(bot.position_side, "LONG")
            self.assertAlmostEqual(bot.position, 0.25)

    def test_is_price_volume_only_blocks_new_non_pv_datasets(self) -> None:
        self.assertFalse(is_price_volume_only("rank(analyst_count_decreasing_next_quarter_eps_7d_short)"))
        self.assertFalse(is_price_volume_only("group_rank(opt3_call_volume, subindustry)"))
        self.assertFalse(is_price_volume_only("rank(adj_net_income_median / cap)"))
        self.assertTrue(is_price_volume_only("group_rank(ts_delta(close, 5), subindustry)"))

    def test_deu_profile_and_fastexpr_linter_guards(self) -> None:
        self.assertNotIn("TOP300", CONSULTANT_REGION_PROFILES["DEU"].universes)
        self.assertEqual(CONSULTANT_REGION_PROFILES["DEU"].universes, ("TOP500",))

        r_bare = lint_fastexpr("ts_backfill(vec_sum, 20)", {"region": "USA"}, consultant_mode=True)
        self.assertFalse(r_bare["ok"])
        self.assertIn("FE04", r_bare["rules_triggered"])

        r_filer = lint_fastexpr("group_rank(vec_avg(fnd14_company_is_active_filer), subindustry)", {"region": "USA"}, consultant_mode=True)
        self.assertFalse(r_filer["ok"])

        deep_expr = "rank(" * 65 + "close" + ")" * 65
        r_64 = lint_fastexpr(deep_expr, {"region": "USA"}, consultant_mode=True)
        self.assertFalse(r_64["ok"])
        self.assertIn("FE14", r_64["rules_triggered"])

        for name, tmpl in GOLD_UNUSED_OP_PROBES:
            self.assertFalse(contains_locked_above_gold_operator(tmpl.format(f="close")), f"Locked op in {name}")

    def test_vec_sum_extraction_and_homogeneous_retest_batch(self) -> None:
        self.assertEqual(_extract_primary_field("ts_backfill(vec_sum(anl21_val), 20)"), "vec_sum(anl21_val)")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            db = Path(td) / "rre.db"
            eng = ReserveRetestEngine(db)
            eng.seed_jobs([
                {"alpha_id": "R1", "expression": "rank(close / ts_delay(close, 5))", "sharpe": 2.0, "fitness": 1.5, "region": "USA"},
                {"alpha_id": "R2", "expression": "rank(vwap / close)", "sharpe": 1.9, "fitness": 1.4, "region": "EUR"},
            ])
            b1 = eng.pop_next_batch(batch_size=5)
            sigs = {(x["settings"]["region"], x["settings"]["simulationMode"], x["settings"].get("delay", 1), x["settings"].get("universe", "")) for x in b1}
            self.assertEqual(len(sigs), 1)


if __name__ == "__main__":
    unittest.main()
