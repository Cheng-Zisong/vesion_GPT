from __future__ import annotations

import numpy as np
import torch
from torch import nn

from rl.model import HybridActorCritic
from rl.rollout import compute_gae


class PPOTrainer:
    def __init__(self, policy: HybridActorCritic, cfg: dict, *, device: str = "cpu"):
        self.policy = policy.to(device)
        self.device = torch.device(device)
        p = cfg["ppo"]
        self.gamma = float(p["gamma"])
        self.gae_lambda = float(p["gae_lambda"])
        self.clip_eps = float(p["clip_eps"])
        self.value_coef = float(p["value_coef"])
        self.entropy_coef = float(p["entropy_coef"])
        self.max_grad_norm = float(p["max_grad_norm"])
        self.target_kl = float(p["target_kl"])
        self.epochs = int(p["update_epochs"])
        self.minibatch_size = int(p["minibatch_size"])
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=float(p["lr"]))

    def update(self, rollout: dict[str, np.ndarray]) -> dict[str, float]:
        advantages, returns = compute_gae(
            rollout["rewards"], rollout["values"], self.gamma, self.gae_lambda
        )
        t_steps, batch = advantages.shape
        n = t_steps * batch
        adv = advantages.reshape(n)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        obs = torch.as_tensor(rollout["obs"].reshape(n, -1), dtype=torch.float32, device=self.device)
        old_logp = torch.as_tensor(rollout["old_logp"].reshape(n), dtype=torch.float32, device=self.device)
        adv_t = torch.as_tensor(adv, dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(returns.reshape(n), dtype=torch.float32, device=self.device)
        actions = {
            "isac": torch.as_tensor(rollout["action_isac"].reshape(n), dtype=torch.long, device=self.device),
            "uav_cpu": torch.as_tensor(rollout["action_uav_cpu"].reshape(n), dtype=torch.long, device=self.device),
            "bs_cpu": torch.as_tensor(rollout["action_bs_cpu"].reshape(n), dtype=torch.long, device=self.device),
            "z_u": torch.as_tensor(rollout["action_z_u"].reshape(n), dtype=torch.float32, device=self.device),
            "z_o": torch.as_tensor(rollout["action_z_o"].reshape(n, -1), dtype=torch.float32, device=self.device),
            "z_b": torch.as_tensor(rollout["action_z_b"].reshape(n), dtype=torch.float32, device=self.device),
        }
        masks = {
            "isac": torch.as_tensor(rollout["mask_isac_mask"].reshape(n, -1), dtype=torch.bool, device=self.device),
            "uav": torch.as_tensor(rollout["mask_uav_mask"].reshape(n, -1), dtype=torch.bool, device=self.device),
            "bs": torch.as_tensor(rollout["mask_bs_mask"].reshape(n, -1), dtype=torch.bool, device=self.device),
        }
        active = {
            "z_u": torch.as_tensor(rollout["active_z_u_active"].reshape(n), dtype=torch.bool, device=self.device),
            "z_o": torch.as_tensor(rollout["active_z_o_active"].reshape(n), dtype=torch.bool, device=self.device),
            "z_b": torch.as_tensor(rollout["active_z_b_active"].reshape(n), dtype=torch.bool, device=self.device),
        }

        losses_p, losses_v, entropies, kls, clipfracs = [], [], [], [], []
        early_stop = False
        updates_done = 0
        for _epoch in range(self.epochs):
            perm = torch.randperm(n, device=self.device)
            for start in range(0, n, self.minibatch_size):
                idx = perm[start:start + self.minibatch_size]
                new_logp, entropy, value = self.policy.evaluate_actions(
                    obs[idx],
                    {k: v[idx] for k, v in actions.items()},
                    {k: v[idx] for k, v in masks.items()},
                    {k: v[idx] for k, v in active.items()},
                )
                log_ratio = new_logp - old_logp[idx]
                ratio = torch.exp(torch.clamp(log_ratio, -20.0, 20.0))
                surr1 = ratio * adv_t[idx]
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_t[idx]
                policy_loss = -torch.minimum(surr1, surr2).mean()
                value_loss = 0.5 * torch.mean((value - ret_t[idx]) ** 2)
                entropy_mean = entropy.mean()
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy_mean

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = torch.mean(old_logp[idx] - new_logp).item()
                    clipfrac = torch.mean((torch.abs(ratio - 1.0) > self.clip_eps).float()).item()
                losses_p.append(float(policy_loss.detach().cpu()))
                losses_v.append(float(value_loss.detach().cpu()))
                entropies.append(float(entropy_mean.detach().cpu()))
                kls.append(approx_kl)
                clipfracs.append(clipfrac)
                updates_done += 1
                if approx_kl > self.target_kl:
                    early_stop = True
                    break
            if early_stop:
                break
        return {
            "policy_loss": float(np.mean(losses_p)) if losses_p else 0.0,
            "value_loss": float(np.mean(losses_v)) if losses_v else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "approx_kl": float(np.mean(kls)) if kls else 0.0,
            "clipfrac": float(np.mean(clipfracs)) if clipfracs else 0.0,
            "optimizer_steps": float(updates_done),
            "kl_early_stop": float(early_stop),
        }
