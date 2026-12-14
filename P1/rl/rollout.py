from __future__ import annotations

import numpy as np

from mec.queues import HybridMECEnv
from rl.model import HybridActorCritic


def collect_rollout_batch(env: HybridMECEnv, policy: HybridActorCritic,
                          batch_size: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Collect one batch of full N-slot episodes in parallel."""
    obs = env.reset(batch_size)
    obs_buf, rew_buf, value_buf, logp_buf = [], [], [], []
    action_buf = {k: [] for k in ("isac", "uav_cpu", "bs_cpu", "z_u", "z_o", "z_b")}
    mask_buf = {k: [] for k in ("isac_mask", "uav_mask", "bs_mask")}
    active_buf = {k: [] for k in ("z_u_active", "z_o_active", "z_b_active")}

    for _ in range(env.N):
        context = env.action_context()
        sample = policy.act(obs, context, deterministic=False)
        rewards, done, _ = env.step(sample)
        obs_buf.append(obs.copy())
        rew_buf.append(rewards.copy())
        value_buf.append(sample["value"].copy())
        logp_buf.append(sample["logp"].copy())
        for key in action_buf:
            action_buf[key].append(sample[key].copy())
        for key in mask_buf:
            mask_buf[key].append(sample[key].copy())
        for key in active_buf:
            active_buf[key].append(sample[key].copy())
        if done:
            break
        obs = env.observe()

    if len(rew_buf) != env.N:
        raise RuntimeError(f"Expected {env.N} steps, collected {len(rew_buf)}")
    rollout = {
        "obs": np.stack(obs_buf, axis=0),
        "rewards": np.stack(rew_buf, axis=0),
        "values": np.stack(value_buf, axis=0),
        "old_logp": np.stack(logp_buf, axis=0),
    }
    for key, values in action_buf.items():
        rollout[f"action_{key}"] = np.stack(values, axis=0)
    for key, values in mask_buf.items():
        rollout[f"mask_{key}"] = np.stack(values, axis=0)
    for key, values in active_buf.items():
        rollout[f"active_{key}"] = np.stack(values, axis=0)
    metrics = env.episode_metrics()
    return rollout, metrics


def compute_gae(rewards: np.ndarray, values: np.ndarray,
                gamma: float, gae_lambda: float) -> tuple[np.ndarray, np.ndarray]:
    """Finite-horizon GAE; terminal bootstrap is exactly zero."""
    t_steps, batch = rewards.shape
    advantages = np.zeros_like(rewards, dtype=np.float32)
    last_gae = np.zeros(batch, dtype=np.float32)
    for t in range(t_steps - 1, -1, -1):
        next_value = np.zeros(batch, dtype=np.float32) if t == t_steps - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_value - values[t]
        last_gae = delta + gamma * gae_lambda * last_gae
        advantages[t] = last_gae
    returns = advantages + values
    return advantages, returns
