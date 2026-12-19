"""
Reinforcement Learning Trading Environment (Gymnasium compatible).
Key features:
1. Differential Sharpe / Risk-Adjusted Reward formulation
2. Friction Modeling (Maker/Taker commission fees & slippage)
3. Action space: Continuous position sizing [-1.0, 1.0] (Short to Long) or Discrete [0, 1, 2]
4. Observation space: Multi-factor technical and microstructure state vector + agent position state
5. Dynamic Drawdown penalty & liquidation guardrails
"""

import math
from typing import Any

import numpy as np
import pandas as pd


class CryptoTradingEnv:
    """
    Custom Standalone Gymnasium-compliant Trading Environment.
    Can be used directly or wrapped with gymnasium.Env.
    """

    def __init__(
        self,
        df_features: pd.DataFrame,
        feature_cols: list,
        initial_balance: float = 10000.0,
        fee_rate: float = 0.0005,
        slippage: float = 0.0002,
        max_drawdown_limit: float = 0.25,
        reward_type: str = "sharpe_differential",
        position_deadband: float = 0.15,
        min_holding_bars: int = 30,
        rebalance_cooldown: int = 15,
        funding_rate_per_bar: float = 0.0,
        turnover_penalty_rate: float = 0.1,
        drawdown_penalty_rate: float = 1.5,
    ):
        self.df = df_features.reset_index(drop=True)
        self._feat_arr = np.nan_to_num(
            self.df[feature_cols].to_numpy(dtype=np.float32),
            nan=0.0,
            posinf=1.0,
            neginf=-1.0,
        )
        self._close_arr = self.df["Close"].to_numpy(dtype=np.float64)
        if "funding_rate" in self.df.columns:
            self._funding_arr = np.nan_to_num(
                self.df["funding_rate"].to_numpy(dtype=np.float64),
                nan=float(funding_rate_per_bar),
                posinf=float(funding_rate_per_bar),
                neginf=float(funding_rate_per_bar),
            )
        elif "FundingRate" in self.df.columns:
            self._funding_arr = np.nan_to_num(
                self.df["FundingRate"].to_numpy(dtype=np.float64),
                nan=float(funding_rate_per_bar),
                posinf=float(funding_rate_per_bar),
                neginf=float(funding_rate_per_bar),
            )
        else:
            self._funding_arr = None
        self.feature_cols = feature_cols
        self.initial_balance = initial_balance
        self.fee_rate = fee_rate
        self.slippage = slippage
        self.max_drawdown_limit = max_drawdown_limit
        self.reward_type = reward_type
        self.position_deadband = float(position_deadband)
        self.min_holding_bars = int(min_holding_bars)
        self.rebalance_cooldown = int(rebalance_cooldown)
        self.funding_rate_per_bar = float(funding_rate_per_bar)
        self.turnover_penalty_rate = float(turnover_penalty_rate)
        self.drawdown_penalty_rate = float(drawdown_penalty_rate)

        self.state_dim = len(feature_cols) + 2
        self.action_dim = 1

        self.current_step = 0
        self.max_steps = len(self.df) - 1

        self.balance = initial_balance
        self.position = 0.0
        self.entry_price = 0.0
        self.peak_equity = initial_balance
        self.returns_history = []
        self.bars_in_position = 0
        self.bars_since_rebalance = self.rebalance_cooldown
        self._dsr_eta: float = 0.01
        self._dsr_a: float = 0.0
        self._dsr_b: float = 0.0
        self._prev_drawdown: float = 0.0
        self.impact_coeff: float = 0.0003

    def reset(self) -> np.ndarray:
        self.current_step = 0
        self.balance = self.initial_balance
        self.position = 0.0
        self.entry_price = 0.0
        self.peak_equity = self.initial_balance
        self.returns_history = []
        self.bars_in_position = 0
        self.bars_since_rebalance = self.rebalance_cooldown
        self._dsr_eta: float = 0.01
        self._dsr_a: float = 0.0
        self._dsr_b: float = 0.0
        self._prev_drawdown: float = 0.0
        self.impact_coeff: float = 0.0003
        return self._get_observation()

    def _get_observation(self) -> np.ndarray:
        feat_vec = self._feat_arr[self.current_step]
        current_price = float(self._close_arr[self.current_step])
        unrealized_pnl = 0.0
        if self.position != 0 and self.entry_price > 0:
            unrealized_pnl = self.position * (current_price - self.entry_price) / self.entry_price

        agent_state = np.array([self.position, unrealized_pnl], dtype=np.float32)
        obs = np.concatenate([feat_vec, agent_state])
        return obs

    def step(self, action: float) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        """
        Executes one step in the trading environment.
        action: Target position weight in [-1.0, 1.0].
        """
        raw_act = float(action)
        if not math.isfinite(raw_act):
            raw_act = 0.0
        proposed_action = float(np.clip(raw_act, -1.0, 1.0))
        delta = proposed_action - self.position
        action = proposed_action
        blocked_reason = None
        if abs(delta) < self.position_deadband:
            action = self.position
            blocked_reason = "DEADBAND"
        elif self.position != 0.0 and self.bars_in_position < self.min_holding_bars:
            action = self.position
            blocked_reason = "MIN_HOLDING"
        elif self.bars_since_rebalance < self.rebalance_cooldown:
            action = self.position
            blocked_reason = "COOLDOWN"
        current_price = float(self._close_arr[self.current_step])
        next_step = self.current_step + 1
        next_price = float(self._close_arr[next_step])

        if math.isfinite(current_price) and math.isfinite(next_price) and current_price > 0.0 and next_price > 0.0:
            price_ret = (next_price - current_price) / current_price
        else:
            price_ret = 0.0

        position_delta = abs(action - self.position)
        linear_cost = position_delta * (self.fee_rate + self.slippage)
        impact_cost = self.impact_coeff * (position_delta ** 1.5)
        trading_cost = linear_cost + impact_cost
        bar_funding_rate = (
            float(self._funding_arr[self.current_step])
            if self._funding_arr is not None
            else self.funding_rate_per_bar
        )
        funding_cost = action * bar_funding_rate
        cost = trading_cost + funding_cost

        gross_return = action * price_ret
        net_return = gross_return - cost
        if not math.isfinite(net_return):
            net_return = 0.0
        self.returns_history.append(net_return)

        self.balance = max(0.0, self.balance * (1.0 + net_return))
        self.peak_equity = max(self.peak_equity, self.balance)
        drawdown = (self.peak_equity - self.balance) / (self.peak_equity + 1e-9)
        delta_dd = max(0.0, drawdown - self._prev_drawdown)
        self._prev_drawdown = drawdown

        reward = self._calculate_reward(net_return, delta_dd, position_delta)

        if action != self.position:
            self.position = action
            self.entry_price = next_price if (action != 0 and math.isfinite(next_price) and next_price > 0.0) else 0.0
            self.bars_in_position = 0
            self.bars_since_rebalance = 0
        else:
            self.bars_since_rebalance += 1
            if self.position != 0.0:
                self.bars_in_position += 1

        self.current_step = next_step
        done = (self.current_step >= self.max_steps) or (drawdown >= self.max_drawdown_limit) or (self.balance <= 0.0)

        info = {
            "step": self.current_step,
            "balance": self.balance,
            "net_return": net_return,
            "drawdown": drawdown,
            "position": self.position,
            "close_price": next_price,
            "proposed_position": proposed_action,
            "executed_position": self.position,
            "action_blocked_reason": blocked_reason,
            "turnover": position_delta,
            "trading_cost": trading_cost,
            "funding_cost": funding_cost,
            "bars_in_position": self.bars_in_position,
            "bars_since_rebalance": self.bars_since_rebalance,
        }

        obs = self._get_observation() if not done else np.zeros(self.state_dim, dtype=np.float32)
        return obs, float(reward), done, info

    def _calculate_reward(self, net_return: float, delta_dd: float, delta_pos: float) -> float:
        """Online Differential Sharpe Ratio (Moody & Saffell) + incremental drawdown & turnover penalty."""
        if self.reward_type == "sharpe_differential":
            dA = net_return - self._dsr_a
            dB = (net_return ** 2) - self._dsr_b
            denom = max(self._dsr_b - (self._dsr_a ** 2), 1e-8) ** 1.5
            dsr = (self._dsr_b * dA - 0.5 * self._dsr_a * dB) / denom if self.current_step > 5 else net_return * 100.0
            self._dsr_a += self._dsr_eta * dA
            self._dsr_b += self._dsr_eta * dB
            base_reward = float(np.clip(dsr, -10.0, 10.0))
        else:
            base_reward = net_return * 100.0

        dd_penalty = self.drawdown_penalty_rate * delta_dd * 100.0
        turnover_penalty = self.turnover_penalty_rate * delta_pos
        return float(base_reward - dd_penalty - turnover_penalty)


OVERLAY_SCALE_ACTIONS: tuple[float, ...] = (0.0, 0.5, 1.0, 1.25)


class PositionOverlayRLEnv:
    def __init__(
        self,
        df_features: pd.DataFrame,
        feature_cols: list[str],
        base_signals: np.ndarray | pd.Series,
        *,
        initial_balance: float = 10000.0,
        fee_rate: float = 0.00035,
        slippage: float = 0.00010,
        drawdown_penalty_rate: float = 2.0,
        turnover_penalty_rate: float = 0.08,
        max_drawdown_limit: float = 0.25,
    ) -> None:
        self.df = df_features.reset_index(drop=True)
        self.feature_cols = list(feature_cols)
        self._feat_arr = np.nan_to_num(
            self.df[self.feature_cols].to_numpy(dtype=np.float32),
            nan=0.0,
            posinf=3.0,
            neginf=-3.0,
        )
        self._close_arr = pd.to_numeric(self.df["Close"], errors="coerce").ffill().bfill().to_numpy(dtype=np.float64)
        self._base_sig = np.nan_to_num(np.asarray(base_signals, dtype=np.float64), nan=0.0, posinf=1.0, neginf=-1.0)
        self.initial_balance = float(initial_balance)
        self.fee_rate = float(fee_rate)
        self.slippage = float(slippage)
        self.drawdown_penalty_rate = float(drawdown_penalty_rate)
        self.turnover_penalty_rate = float(turnover_penalty_rate)
        self.max_drawdown_limit = float(max_drawdown_limit)
        self.state_dim = len(self.feature_cols) + 4
        self.action_dim = 1
        self.max_steps = max(1, len(self.df) - 1)
        self.reset()

    def reset(self) -> np.ndarray:
        self.current_step = 0
        self.balance = self.initial_balance
        self.peak_equity = self.initial_balance
        self.position = 0.0
        self.entry_price = 0.0
        self.bars_held = 0
        self._prev_dd = 0.0
        self._dsr_a = 0.0
        self._dsr_b = 0.0
        self._dsr_eta = 0.02
        self.returns_history: list[float] = []
        return self._obs()

    def _obs(self) -> np.ndarray:
        i = min(self.current_step, len(self._feat_arr) - 1)
        px = float(self._close_arr[i])
        unr = 0.0
        if self.position != 0.0 and self.entry_price > 0.0 and px > 0.0:
            unr = np.clip(self.position * (px - self.entry_price) / self.entry_price, -1.0, 1.0)
        dd = (self.peak_equity - self.balance) / max(self.peak_equity, 1e-9)
        base_s = float(self._base_sig[i]) if i < len(self._base_sig) else 0.0
        extra = np.array([self.position, unr, dd, base_s], dtype=np.float32)
        return np.concatenate([self._feat_arr[i], extra]).astype(np.float32)

    @staticmethod
    def map_action_to_scale(raw_action: float) -> float:
        a = max(-1.0, min(1.0, float(raw_action)))
        if a < -0.5:
            return OVERLAY_SCALE_ACTIONS[0]
        if a < 0.0:
            return OVERLAY_SCALE_ACTIONS[1]
        if a < 0.55:
            return OVERLAY_SCALE_ACTIONS[2]
        return OVERLAY_SCALE_ACTIONS[3]

    def step(self, raw_action: float) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        scale = self.map_action_to_scale(raw_action)
        base_pos = float(self._base_sig[self.current_step]) if self.current_step < len(self._base_sig) else 0.0
        target_pos = base_pos * scale
        cur_px = float(self._close_arr[self.current_step])
        nxt_step = min(self.current_step + 1, self.max_steps)
        nxt_px = float(self._close_arr[nxt_step])
        ret = (nxt_px - cur_px) / cur_px if (math.isfinite(cur_px) and math.isfinite(nxt_px) and cur_px > 0.0) else 0.0
        turnover = abs(target_pos - self.position)
        cost = turnover * (self.fee_rate + self.slippage)
        net_ret = (target_pos * ret) - cost
        if not math.isfinite(net_ret):
            net_ret = 0.0
        self.returns_history.append(net_ret)
        self.balance = max(0.0, self.balance * (1.0 + net_ret))
        self.peak_equity = max(self.peak_equity, self.balance)
        dd = (self.peak_equity - self.balance) / max(self.peak_equity, 1e-9)
        delta_dd = max(0.0, dd - self._prev_dd)
        self._prev_dd = dd

        dA = net_ret - self._dsr_a
        dB = (net_ret ** 2) - self._dsr_b
        denom = max(self._dsr_b - (self._dsr_a ** 2), 1e-8) ** 1.5
        dsr = (self._dsr_b * dA - 0.5 * self._dsr_a * dB) / denom if self.current_step > 5 else net_ret * 100.0
        self._dsr_a += self._dsr_eta * dA
        self._dsr_b += self._dsr_eta * dB
        reward = float(np.clip(dsr, -10.0, 10.0)) - self.drawdown_penalty_rate * delta_dd * 100.0 - self.turnover_penalty_rate * turnover

        if target_pos != self.position:
            self.position = target_pos
            self.entry_price = nxt_px if target_pos != 0.0 else 0.0
            self.bars_held = 0
        elif self.position != 0.0:
            self.bars_held += 1
        self.current_step = nxt_step
        done = (self.current_step >= self.max_steps) or (dd >= self.max_drawdown_limit) or (self.balance <= 0.0)
        obs = self._obs() if not done else np.zeros(self.state_dim, dtype=np.float32)
        return obs, reward, done, {
            "balance": self.balance,
            "net_return": net_ret,
            "drawdown": dd,
            "scale": scale,
            "position": self.position,
            "turnover": turnover,
        }
