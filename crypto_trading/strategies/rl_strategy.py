"""
Reinforcement Learning Policy Strategy Integration.
Connects trained PPO Agent into the BacktestEngine and BotRunner.
Supports continuous position weight [-1.0, 1.0] discretization or direct sizing.
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
import pandas as pd

from crypto_trading.model_governance import validate_model_manifest
from crypto_trading.feature_engineer import CryptoFeatureEngineer
from crypto_trading.strategies.momentum_breakout import BaseStrategy

try:
    from crypto_trading.rl_agent import PPOAgent
except (ImportError, OSError):
    PPOAgent = None


class RLAlphaStrategy(BaseStrategy):
    ARCHIVED = True
    RESEARCH_ONLY = True
    DO_NOT_DEPLOY = True
    """
    深度強化學習 (PPO) 自適應部位交易策略
    - 觀察當前多因子狀態、微觀結構以及自身帳戶部位損益狀態
    - 輸出最優持倉權重 [-1.0, 1.0]
    - 自動依據手續費與市場波動度調節換手率
    """

    def __init__(
        self,
        agent_weights_path: str | None = None,
        feature_engineer: CryptoFeatureEngineer | None = None,
        allow_unverified: bool = False,
    ):
        self.fe = feature_engineer or CryptoFeatureEngineer()
        self.agent = None
        self.weights_path = agent_weights_path
        self.allow_unverified = allow_unverified
        self.model_status = "MODEL_UNAVAILABLE"
        self.is_ready = False
        if self.weights_path and os.path.exists(self.weights_path):
            self.is_ready = True

    def _ensure_agent(self, state_dim: int):
        if PPOAgent is None:
            return False
        if self.agent is None:
            if not self.is_ready:
                return False
            manifest_path = self.weights_path.replace(".pt", "_manifest.json")
            meta = {}
            if os.path.exists(manifest_path):
                try:
                    with open(manifest_path, "r", encoding="utf-8") as f:
                        meta = json.load(f)
                    if "state_dim" in meta:
                        state_dim = int(meta["state_dim"])
                    elif "feature_columns" in meta:
                        state_dim = len(meta["feature_columns"]) + 2
                except Exception:
                    meta = {}
            if not self.allow_unverified:
                decision = validate_model_manifest(self.weights_path, require_inference_approval=True)
                if not decision.allowed:
                    self.is_ready = False
                    self.model_status = decision.status
                    return False
                meta = decision.manifest
            self.agent = PPOAgent(state_dim=state_dim, action_dim=1)
            self.agent.load(self.weights_path)
            return True
        return True

    def generate_signals(
        self,
        df: pd.DataFrame,
        *,
        btc_df: pd.DataFrame | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        df = df.copy()
        if not self.is_ready:
            df["signal"] = 0.0
            df["rl_action"] = 0.0
            df["model_status"] = getattr(self, "model_status", "MODEL_UNAVAILABLE")
            return df

        processed = self.fe.compute_features(df)
        feature_cols = self.fe.feature_columns

        state_dim = len(feature_cols) + 2
        if not self._ensure_agent(state_dim):
            df["signal"] = 0.0
            df["rl_action"] = 0.0
            df["model_status"] = getattr(self, "model_status", "MODEL_UNAVAILABLE")
            return df

        signals = np.zeros(len(df))
        current_pos = 0.0
        entry_price = df["Close"].iloc[0]

        for i in range(len(df)):
            curr_row = processed.iloc[i]
            if curr_row[feature_cols].isna().any():
                signals[i] = 0.0
                continue

            curr_price = curr_row["Close"]
            unrealized_pnl = 0.0
            if current_pos != 0 and entry_price > 0:
                unrealized_pnl = current_pos * (curr_price - entry_price) / entry_price

            feat_vec = curr_row[feature_cols].values.astype(np.float32)
            feat_vec = np.nan_to_num(feat_vec, nan=0.0)
            obs = np.concatenate([feat_vec, [current_pos, unrealized_pnl]])

            action, _, _ = self.agent.select_action(obs, evaluate=True)

            if action > 0.3:
                pos_signal = 1.0
            elif action < -0.3:
                pos_signal = -1.0
            else:
                pos_signal = 0.0

            if pos_signal != current_pos:
                current_pos = pos_signal
                entry_price = curr_price

            signals[i] = pos_signal

        df["signal"] = signals
        return df


class RLPositionOverlayWrapper:
    def __init__(self, base_strategy: Any, *, weights_path: str | None = None, enabled: bool = False) -> None:
        self.base_strategy = base_strategy
        self.weights_path = weights_path
        self.enabled = bool(enabled) and bool(weights_path) and os.path.exists(str(weights_path))
        self._agent = None
        self.preferred_timeframe = getattr(base_strategy, "preferred_timeframe", "4h")

    def _load(self, state_dim: int) -> bool:
        if (not self.enabled) or PPOAgent is None:
            return False
        if self._agent is None:
            try:
                self._agent = PPOAgent(state_dim=state_dim, action_dim=1)
                self._agent.load(str(self.weights_path))
            except Exception:
                self.enabled = False
                return False
        return True

    def scale_signal(self, obs: np.ndarray, base_signal: float) -> float:
        if (not self.enabled) or abs(base_signal) <= 1e-12:
            return float(base_signal)
        if not self._load(len(obs)):
            return float(base_signal)
        from crypto_trading.rl_env import PositionOverlayRLEnv
        act, _, _ = self._agent.select_action(obs, evaluate=True)
        return float(base_signal) * PositionOverlayRLEnv.map_action_to_scale(act)
