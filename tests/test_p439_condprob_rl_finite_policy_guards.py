"""Real-object unit tests for P439 ConditionalProbRLStrategy belief-state and RL policy finite guards."""

from __future__ import annotations

import math
import unittest

import numpy as np

from crypto_trading.strategies.conditional_prob_rl_strategy import (
    BeliefSnapshot,
    BeliefStateContextualRLPolicy,
)


class TestP439CondProbRLFinitePolicyGuards(unittest.TestCase):
    def test_belief_snapshot_to_vector_sanitizes_nan_and_inf(self) -> None:
        snap = BeliefSnapshot(
            p_long_short_h=float("nan"),
            p_short_short_h=0.4,
            p_long_long_h=float("inf"),
            p_short_long_h=0.2,
            ev_atr_long=float("nan"),
            ev_atr_short=-0.5,
            posterior_confidence=float("nan"),
            trend_z=float("-inf"),
            vol_regime=1.0,
            current_pos=0.0,
            ofi_score=float("nan"),
        )
        vec = snap.to_vector()
        self.assertEqual(vec.shape, (12,))
        self.assertTrue(np.all(np.isfinite(vec)))
        self.assertEqual(float(vec[0]), 1.0)

    def test_select_action_blocks_nan_confidence_and_non_finite_q(self) -> None:
        policy = BeliefStateContextualRLPolicy(min_posterior_confidence=0.35)
        snap_nan_conf = BeliefSnapshot(
            p_long_short_h=0.85,
            p_short_short_h=0.15,
            p_long_long_h=0.85,
            p_short_long_h=0.15,
            ev_atr_long=2.5,
            ev_atr_short=-2.0,
            posterior_confidence=float("nan"),
            trend_z=2.0,
            vol_regime=0.5,
            current_pos=0.0,
            ofi_score=0.5,
        )
        act, q_val = policy.select_action(snap_nan_conf)
        self.assertEqual(act, 0.0)
        self.assertTrue(math.isfinite(q_val))

        policy.weights[0, 0] = float("nan")
        act2, q_val2 = policy.select_action(snap_nan_conf)
        self.assertEqual(act2, 0.0)
        self.assertEqual(q_val2, 0.0)

    def test_online_finetune_step_ignores_nan_state_or_prev_pos(self) -> None:
        policy = BeliefStateContextualRLPolicy()
        w_before = policy.weights.copy()
        bad_vec = np.ones(12, dtype=np.float64)
        bad_vec[3] = float("nan")
        policy.online_finetune_step(bad_vec, 0.01, 0.0)
        policy.online_finetune_step(np.ones(12, dtype=np.float64), 0.01, float("nan"))
        self.assertEqual(policy.updates, 0)
        self.assertTrue(np.array_equal(policy.weights, w_before))

        policy.online_finetune_step(np.ones(12, dtype=np.float64), 0.01, 0.0)
        self.assertEqual(policy.updates, 1)
        self.assertTrue(np.all(np.isfinite(policy.weights)))


if __name__ == "__main__":
    unittest.main()
