"""
Reinforcement Learning PPO (Proximal Policy Optimization) Agent for Alpha Trading.
Implemented in pure PyTorch for universal compatibility (CPU / CUDA / Kaggle).
Architecture:
- Actor-Critic Shared Feature Extractor or Dual Network with LayerNorm & Tanh/Gaussian head
- Generalized Advantage Estimation (GAE)
- Clipped surrogate objective with Value Loss and Entropy Bonus
- Continuous action space [-1.0, 1.0] for position sizing
"""

import math
import os

import numpy as np
import torch
from torch import nn, optim
from torch.distributions import Normal


class ActorCritic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int = 1, hidden_dim: int = 128):
        super().__init__()

        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Mish(),
        )

        self.actor_mean = nn.Sequential(nn.Linear(hidden_dim, 64), nn.Mish(), nn.Linear(64, action_dim), nn.Tanh())
        self.actor_log_std = nn.Parameter(torch.full((action_dim,), -0.5))

        self.critic = nn.Sequential(nn.Linear(hidden_dim, 64), nn.Mish(), nn.Linear(64, 1))

    def forward(self, state: torch.Tensor) -> tuple[Normal, torch.Tensor]:
        features = self.shared(state)
        mean = self.actor_mean(features)
        std = torch.exp(torch.clamp(self.actor_log_std, -2.0, 0.5))
        dist = Normal(mean, std)
        value = self.critic(features)
        return dist, value


class PPOAgent:
    def __init__(
        self,
        state_dim: int,
        action_dim: int = 1,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        c_val: float = 0.5,
        c_ent: float = 0.01,
        device: str = "cpu",
    ):
        self.device = torch.device(device if torch.cuda.is_available() and device != "cpu" else "cpu")
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.c_val = c_val
        self.c_ent = c_ent

        self.policy = ActorCritic(state_dim, action_dim).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.policy_old = ActorCritic(state_dim, action_dim).to(self.device)
        self.policy_old.load_state_dict(self.policy.state_dict())

    def select_action(self, state: np.ndarray, evaluate: bool = False) -> tuple[float, float, float]:
        """
        Returns (action, log_prob, value)
        If evaluate=True, takes deterministic action (distribution mean).
        """
        arr = np.asarray(state, dtype=np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=5.0, neginf=-5.0)
        state_t = torch.as_tensor(arr, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            dist, value = self.policy_old(state_t)
            raw_action = dist.mean if evaluate else dist.sample()
            log_prob = dist.log_prob(raw_action).sum(dim=-1)
            action = torch.clamp(raw_action, -1.0, 1.0)

        act_v = float(action.cpu().numpy()[0, 0])
        lp_v = float(log_prob.cpu().numpy()[0])
        val_v = float(value.cpu().numpy()[0, 0])
        return (
            act_v if math.isfinite(act_v) else 0.0,
            lp_v if math.isfinite(lp_v) else 0.0,
            val_v if math.isfinite(val_v) else 0.0,
        )

    def compute_gae(
        self,
        rewards: list[float],
        values: list[float],
        dones: list[bool],
        next_value: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        advantages = []
        gae = 0
        values_ext = values + [next_value]

        for step in reversed(range(len(rewards))):
            delta = rewards[step] + self.gamma * values_ext[step + 1] * (1 - dones[step]) - values_ext[step]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[step]) * gae
            advantages.insert(0, gae)

        returns = [adv + val for adv, val in zip(advantages, values)]
        return torch.FloatTensor(advantages).to(self.device), torch.FloatTensor(returns).to(self.device)

    def train_step(
        self,
        states: list[np.ndarray],
        actions: list[float],
        old_log_probs: list[float],
        advantages: torch.Tensor,
        returns: torch.Tensor,
        k_epochs: int = 4,
        batch_size: int = 64,
        target_kl: float = 0.03,
    ) -> dict[str, float]:
        states_t = torch.nan_to_num(
            torch.as_tensor(np.asarray(states, dtype=np.float32), dtype=torch.float32, device=self.device),
            nan=0.0,
            posinf=5.0,
            neginf=-5.0,
        )
        actions_t = torch.nan_to_num(
            torch.as_tensor(np.asarray(actions, dtype=np.float32), dtype=torch.float32, device=self.device),
            nan=0.0,
            posinf=1.0,
            neginf=-1.0,
        ).unsqueeze(-1)
        old_log_probs_t = torch.nan_to_num(
            torch.as_tensor(np.asarray(old_log_probs, dtype=np.float32), dtype=torch.float32, device=self.device),
            nan=0.0,
            posinf=20.0,
            neginf=-20.0,
        ).unsqueeze(-1)

        advantages = torch.nan_to_num(advantages.to(self.device), nan=0.0, posinf=10.0, neginf=-10.0)
        returns = torch.nan_to_num(returns.to(self.device), nan=0.0, posinf=100.0, neginf=-100.0)
        if advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        advantages = advantages.unsqueeze(-1)
        returns = returns.unsqueeze(-1)

        total_loss_accum = 0.0
        policy_loss_accum = 0.0
        value_loss_accum = 0.0
        approx_kl_accum = 0.0
        actual_updates = 0
        kl_early_stopped = False

        n_samples = states_t.size(0)
        if n_samples == 0:
            return {
                "loss": 0.0,
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "approx_kl": 0.0,
                "updates": 0,
            }

        eff_batch = max(1, int(batch_size))
        for _ in range(k_epochs):
            if kl_early_stopped:
                break
            indices = np.random.permutation(n_samples)
            for start in range(0, n_samples, eff_batch):
                idx = indices[start : start + eff_batch]
                b_states = states_t[idx]
                b_actions = actions_t[idx]
                b_old_log_probs = old_log_probs_t[idx]
                b_advantages = advantages[idx]
                b_returns = returns[idx]

                dist, value = self.policy(b_states)
                log_prob = dist.log_prob(b_actions).sum(dim=-1, keepdim=True)
                entropy = dist.entropy().sum(dim=-1, keepdim=True)

                log_ratio = torch.clamp(log_prob - b_old_log_probs, -20.0, 20.0)
                ratios = torch.exp(log_ratio)
                surr1 = ratios * b_advantages
                surr2 = torch.clamp(ratios, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * b_advantages

                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = nn.MSELoss()(value, b_returns)
                loss = policy_loss + self.c_val * value_loss - self.c_ent * entropy.mean()

                if not torch.isfinite(loss):
                    continue

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=0.5)
                self.optimizer.step()

                batch_kl = float(((ratios - 1.0) - log_ratio).detach().mean().item())
                total_loss_accum += float(loss.item())
                policy_loss_accum += float(policy_loss.item())
                value_loss_accum += float(value_loss.item())
                approx_kl_accum += batch_kl if math.isfinite(batch_kl) else 0.0
                actual_updates += 1

                if target_kl > 0.0 and math.isfinite(batch_kl) and batch_kl > 1.5 * target_kl:
                    kl_early_stopped = True
                    break

        self.policy_old.load_state_dict(self.policy.state_dict())
        num_updates = max(1, actual_updates)

        return {
            "loss": total_loss_accum / num_updates,
            "policy_loss": policy_loss_accum / num_updates,
            "value_loss": value_loss_accum / num_updates,
            "approx_kl": approx_kl_accum / num_updates,
            "updates": actual_updates,
        }

    def save(self, filepath: str, metadata: dict | None = None):
        import hashlib
        import json
        from datetime import datetime, timezone
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        torch.save(
            {
                "policy_state_dict": self.policy.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
            },
            filepath,
        )
        h = hashlib.sha256()
        with open(filepath, "rb") as f:
            while chunk := f.read(8192):
                h.update(chunk)
        sha = h.hexdigest()

        manifest = {
            "target": "crypto_ppo",
            "model_name": "crypto_ppo_agent",
            "version": "1.0.0",
            "sha256": sha,
            "weights_sha256": sha,
            "framework": "pytorch_ppo",
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "trained_at": datetime.now(timezone.utc).isoformat(),
        }
        if metadata:
            manifest.update(metadata)
            manifest["sha256"] = sha
            manifest["weights_sha256"] = sha

        mf_path = os.path.splitext(filepath)[0] + "_manifest.json"
        with open(mf_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
        return manifest

    def load(self, filepath: str):
        try:
            checkpoint = torch.load(filepath, map_location=self.device, weights_only=True)
        except TypeError:
            checkpoint = torch.load(filepath, map_location=self.device)
        self.policy.load_state_dict(checkpoint["policy_state_dict"])
        self.policy_old.load_state_dict(checkpoint["policy_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])


def _eval_overlay_returns(returns: list[float], bars_per_year: float = 2190.0) -> dict[str, float]:
    arr = np.asarray(returns, dtype=np.float64)
    if len(arr) == 0:
        return {"net_return_pct": 0.0, "sharpe": 0.0, "max_dd_pct": 0.0}
    eq = np.cumprod(1.0 + np.clip(arr, -0.95, 2.0))
    peak = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
    dd = (peak - eq) / np.maximum(peak, 1e-9)
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    sh = (float(np.mean(arr)) / std) * math.sqrt(bars_per_year) if std > 1e-12 else 0.0
    return {
        "net_return_pct": round(float((eq[-1] - 1.0) * 100.0), 3),
        "sharpe": round(float(sh), 3) if math.isfinite(sh) else 0.0,
        "max_dd_pct": round(float(np.max(dd) * 100.0), 3),
    }


def train_rl_position_overlay(
    df_features,
    feature_cols: list[str],
    base_signals: np.ndarray,
    *,
    episodes: int = 8,
    bars_per_year: float = 2190.0,
    fee_rate: float = 0.00035,
    slippage: float = 0.00010,
    seed: int = 42,
) -> dict:
    from crypto_trading.rl_env import PositionOverlayRLEnv

    torch.manual_seed(seed)
    np.random.seed(seed)
    n = len(df_features)
    i_tr = int(n * 0.60)
    i_va = int(n * 0.80)
    if i_tr < 50 or (i_va - i_tr) < 20 or (n - i_va) < 20:
        return {"ok": False, "error": "INSUFFICIENT_BARS", "n": n}

    tr_df = df_features.iloc[:i_tr].reset_index(drop=True)
    va_df = df_features.iloc[i_tr:i_va].reset_index(drop=True)
    te_df = df_features.iloc[i_va:].reset_index(drop=True)
    tr_sig = np.asarray(base_signals[:i_tr], dtype=np.float64)
    va_sig = np.asarray(base_signals[i_tr:i_va], dtype=np.float64)
    te_sig = np.asarray(base_signals[i_va:], dtype=np.float64)

    env_tr = PositionOverlayRLEnv(tr_df, feature_cols, tr_sig, fee_rate=fee_rate, slippage=slippage)
    agent = PPOAgent(state_dim=env_tr.state_dim, action_dim=1, lr=3e-4)

    def _run_fixed(sub_df, sub_sig):
        e = PositionOverlayRLEnv(sub_df, feature_cols, sub_sig, fee_rate=fee_rate, slippage=slippage)
        e.reset()
        done = False
        while not done:
            _, _, done, _ = e.step(0.25)
        return _eval_overlay_returns(e.returns_history, bars_per_year=bars_per_year)

    def _run_eval(sub_df, sub_sig):
        e = PositionOverlayRLEnv(sub_df, feature_cols, sub_sig, fee_rate=fee_rate, slippage=slippage)
        obs = e.reset()
        done = False
        scales = []
        while not done:
            act, _, _ = agent.select_action(obs, evaluate=True)
            obs, _, done, info = e.step(act)
            scales.append(info["scale"])
        m = _eval_overlay_returns(e.returns_history, bars_per_year=bars_per_year)
        m["avg_scale"] = round(float(np.mean(scales)), 3) if scales else 1.0
        return m

    for _ep in range(max(1, int(episodes))):
        obs = env_tr.reset()
        states, actions, log_probs, rewards, values, dones = [], [], [], [], [], []
        done = False
        while not done:
            act, lp, val = agent.select_action(obs, evaluate=False)
            nobs, rew, done, _ = env_tr.step(act)
            states.append(obs)
            actions.append(act)
            log_probs.append(lp)
            rewards.append(rew)
            values.append(val)
            dones.append(done)
            obs = nobs
        if len(states) >= 8:
            adv, rets = agent.compute_gae(rewards, values, dones, 0.0)
            agent.train_step(states, actions, log_probs, adv, rets, k_epochs=2, batch_size=64)

    val_base = _run_fixed(va_df, va_sig)
    val_rl = _run_eval(va_df, va_sig)
    oos_base = _run_fixed(te_df, te_sig)
    oos_rl = _run_eval(te_df, te_sig)
    promoted = (oos_rl["sharpe"] > oos_base["sharpe"]) and (oos_rl["max_dd_pct"] < oos_base["max_dd_pct"])
    return {
        "ok": True,
        "agent": agent,
        "promoted": bool(promoted),
        "val_baseline": val_base,
        "val_rl": val_rl,
        "oos_baseline": oos_base,
        "oos_rl": oos_rl,
        "splits": {"train": i_tr, "val": i_va - i_tr, "oos": n - i_va},
    }
