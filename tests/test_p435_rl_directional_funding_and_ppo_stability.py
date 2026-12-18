"""Real-object unit tests for P435 RL directional funding carry and PPO stability."""

from __future__ import annotations

import math
import unittest

import numpy as np
import pandas as pd

from crypto_trading.rl_env import CryptoTradingEnv


def _make_df(closes: list[float], funding_rates: list[float] | None = None) -> pd.DataFrame:
    n = len(closes)
    data = {
        "Close": closes,
        "f1": np.linspace(-1.0, 1.0, n),
        "f2": np.zeros(n),
    }
    if funding_rates is not None:
        data["funding_rate"] = funding_rates
    return pd.DataFrame(data)


class TestP435RLDirectionalFundingAndPPOStability(unittest.TestCase):
    def test_short_earns_positive_funding_carry(self) -> None:
        df = _make_df([100.0, 100.0, 100.0], funding_rates=[0.001, 0.001, 0.001])
        env = CryptoTradingEnv(
            df,
            feature_cols=["f1", "f2"],
            fee_rate=0.0,
            slippage=0.0,
            position_deadband=0.0,
            min_holding_bars=0,
            rebalance_cooldown=0,
            funding_rate_per_bar=0.001,
        )
        env.reset()
        env.impact_coeff = 0.0
        _, _, _, info_short = env.step(-1.0)
        self.assertLess(info_short["funding_cost"], 0.0)
        self.assertAlmostEqual(info_short["funding_cost"], -0.001, places=9)
        self.assertAlmostEqual(info_short["net_return"], 0.001, places=9)

        env.reset()
        env.impact_coeff = 0.0
        _, _, _, info_long = env.step(1.0)
        self.assertGreater(info_long["funding_cost"], 0.0)
        self.assertAlmostEqual(info_long["funding_cost"], 0.001, places=9)
        self.assertAlmostEqual(info_long["net_return"], -0.001, places=9)

    def test_non_finite_action_and_zero_price_guards(self) -> None:
        df = _make_df([0.0, 100.0, float("nan"), 105.0])
        env = CryptoTradingEnv(
            df,
            feature_cols=["f1", "f2"],
            position_deadband=0.0,
            min_holding_bars=0,
            rebalance_cooldown=0,
        )
        env.reset()
        obs, reward, done, info = env.step(float("nan"))
        self.assertTrue(np.all(np.isfinite(obs)))
        self.assertTrue(math.isfinite(reward))
        self.assertEqual(info["proposed_position"], 0.0)
        self.assertEqual(info["net_return"], 0.0)
        self.assertFalse(done)

        obs2, reward2, _, info2 = env.step(0.5)
        self.assertTrue(np.all(np.isfinite(obs2)))
        self.assertTrue(math.isfinite(reward2))
        self.assertTrue(math.isfinite(info2["balance"]))

    def test_insolvency_floors_balance_at_zero_and_terminates(self) -> None:
        df = _make_df([100.0, 1.0, 1.0])
        env = CryptoTradingEnv(
            df,
            feature_cols=["f1", "f2"],
            fee_rate=0.05,
            slippage=0.05,
            position_deadband=0.0,
            min_holding_bars=0,
            rebalance_cooldown=0,
            max_drawdown_limit=0.99,
        )
        env.reset()
        _, _, done, info = env.step(1.0)
        self.assertGreaterEqual(info["balance"], 0.0)
        self.assertTrue(done)

    def test_ppo_agent_train_step_sanitizes_nan_and_tracks_kl(self) -> None:
        try:
            import torch
            from crypto_trading.rl_agent import PPOAgent
        except ImportError:
            self.skipTest("torch not installed in this environment")

        agent = PPOAgent(state_dim=4, action_dim=1, device="cpu")
        states = [np.array([0.1, float("nan"), 0.3, -0.2], dtype=np.float32) for _ in range(16)]
        actions = [0.5 if i % 2 == 0 else float("nan") for i in range(16)]
        old_lps = [-0.5 for _ in range(16)]
        adv = torch.tensor([1.0 if i % 2 == 0 else float("nan") for i in range(16)], dtype=torch.float32)
        rets = torch.tensor([0.5 for _ in range(16)], dtype=torch.float32)

        metrics = agent.train_step(states, actions, old_lps, adv, rets, k_epochs=3, batch_size=8, target_kl=0.03)
        self.assertTrue(math.isfinite(metrics["loss"]))
        self.assertTrue(math.isfinite(metrics["approx_kl"]))
        self.assertGreaterEqual(metrics["updates"], 1)

        empty_metrics = agent.train_step([], [], [], torch.tensor([]), torch.tensor([]))
        self.assertEqual(empty_metrics["updates"], 0)


if __name__ == "__main__":
    unittest.main()
