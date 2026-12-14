from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.distributions import Beta, Categorical


def _masked_categorical(logits: torch.Tensor, mask: torch.Tensor, *, check_mask: bool = True) -> Categorical:
    if mask.dtype != torch.bool:
        mask = mask.bool()
    if check_mask and torch.any(~mask.any(dim=-1)):
        raise ValueError("Every categorical action mask must retain at least one action")
    return Categorical(logits=logits.masked_fill(~mask, -1.0e9), validate_args=False)


def _beta_from_raw(raw: torch.Tensor) -> Beta:
    ab = torch.nn.functional.softplus(raw) + 1.0
    return Beta(ab[..., 0], ab[..., 1], validate_args=False)


class HybridActorCritic(nn.Module):
    """Autoregressive 3-Categorical + (K+2)-Beta actor and scalar critic."""

    def __init__(self, obs_dim: int = 88, n_targets: int = 3,
                 hidden: tuple[int, int] = (256, 256)):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.K = int(n_targets)
        h1, h2 = map(int, hidden)
        self.encoder = nn.Sequential(
            nn.Linear(self.obs_dim, h1), nn.Tanh(),
            nn.Linear(h1, h2), nn.Tanh(),
        )
        self.isac_head = nn.Linear(h2, 2 * (self.K + 1))
        self.uav_head = nn.Linear(h2 + 2 * (self.K + 1), self.K + 1)
        self.z_u_head = nn.Linear(h2 + 2 * (self.K + 1) + (self.K + 1), 2)
        self.z_o_head = nn.Linear(h2 + 2 * (self.K + 1) + (self.K + 1) + 1, 2 * self.K)
        self.bs_head = nn.Linear(h2 + 2 * (self.K + 1) + (self.K + 1) + 1 + self.K,
                                 self.K + 1)
        self.z_b_head = nn.Linear(h2 + 2 * (self.K + 1) + (self.K + 1) + 1 + self.K
                                  + (self.K + 1), 2)
        self.critic = nn.Linear(h2, 1)
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=np.sqrt(2.0))
                nn.init.zeros_(module.bias)
        # Small categorical output weights keep the initial policy near-uniform.
        for head in (self.isac_head, self.uav_head, self.bs_head):
            nn.init.orthogonal_(head.weight, gain=0.01)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)

    def _conditionals(self, obs: torch.Tensor, isac: torch.Tensor,
                      uav: torch.Tensor, z_u: torch.Tensor,
                      z_o: torch.Tensor, bs: torch.Tensor):
        h = self.encoder(obs)
        a_oh = torch.nn.functional.one_hot(isac, num_classes=2 * (self.K + 1)).float()
        u_oh = torch.nn.functional.one_hot(uav, num_classes=self.K + 1).float()
        b_oh = torch.nn.functional.one_hot(bs, num_classes=self.K + 1).float()
        logits_i = self.isac_head(h)
        logits_u = self.uav_head(torch.cat([h, a_oh], dim=-1))
        raw_zu = self.z_u_head(torch.cat([h, a_oh, u_oh], dim=-1))
        raw_zo = self.z_o_head(torch.cat([h, a_oh, u_oh, z_u[:, None]], dim=-1))
        logits_b = self.bs_head(torch.cat([h, a_oh, u_oh, z_u[:, None], z_o], dim=-1))
        raw_zb = self.z_b_head(torch.cat([h, a_oh, u_oh, z_u[:, None], z_o, b_oh], dim=-1))
        return h, logits_i, logits_u, raw_zu, raw_zo, logits_b, raw_zb

    @torch.no_grad()
    def act(self, obs_np: np.ndarray, context: dict[str, np.ndarray], *,
            deterministic: bool = False) -> dict[str, np.ndarray]:
        device = next(self.parameters()).device
        B = len(obs_np)
        obs = torch.as_tensor(obs_np, dtype=torch.float32, device=device)
        isac_mask_np = np.asarray(context["isac_mask"], dtype=bool)
        if not np.all(isac_mask_np.any(axis=-1)):
            raise ValueError("Every categorical action mask must retain at least one action")
        isac_mask = torch.as_tensor(isac_mask_np, dtype=torch.bool, device=device)

        h = self.encoder(obs)
        d_i = _masked_categorical(self.isac_head(h), isac_mask, check_mask=False)
        isac = torch.argmax(d_i.logits, dim=-1) if deterministic else d_i.sample()
        isac_np = isac.cpu().numpy()

        rows = np.arange(B)
        uav_masks_np = np.asarray(context["uav_mask_by_isac"][rows, isac_np], dtype=bool)
        if not np.all(uav_masks_np.any(axis=-1)):
            raise ValueError("Every categorical action mask must retain at least one action")
        local_caps_np = context["local_cap_by_isac"][rows, isac_np]
        cap_np = context["capacity_by_action"][rows, isac_np]
        q_u_np = context["q_u"]
        uav_mask = torch.as_tensor(uav_masks_np, dtype=torch.bool, device=device)
        local_caps = torch.as_tensor(local_caps_np, dtype=torch.float32, device=device)
        q_u = torch.as_tensor(q_u_np, dtype=torch.float32, device=device)
        capacity = torch.as_tensor(cap_np, dtype=torch.float32, device=device)

        a_oh = torch.nn.functional.one_hot(isac, num_classes=2 * (self.K + 1)).float()
        h_a = torch.cat([h, a_oh], dim=-1)
        d_u = _masked_categorical(self.uav_head(h_a), uav_mask, check_mask=False)
        uav = torch.argmax(d_u.logits, dim=-1) if deterministic else d_u.sample()
        u_oh = torch.nn.functional.one_hot(uav, num_classes=self.K + 1).float()
        h_au = torch.cat([h_a, u_oh], dim=-1)

        d_zu = _beta_from_raw(self.z_u_head(h_au))
        z_u_active = uav > 0
        z_u_sample = d_zu.mean if deterministic else d_zu.sample()
        zero_b = torch.zeros_like(z_u_sample)
        z_u = torch.where(z_u_active, z_u_sample, zero_b)

        # Vectorized local-capacity subtraction without CPU/GPU nonzero sync.
        safe_col = torch.clamp(uav - 1, min=0)
        local_cap_selected = torch.where(
            z_u_active,
            local_caps.gather(1, safe_col[:, None]).squeeze(1),
            zero_b,
        )
        local = torch.zeros_like(q_u)
        local.scatter_(1, safe_col[:, None], (z_u * local_cap_selected)[:, None])
        q_avail = torch.clamp(q_u - local, min=0.0)
        z_o_active = (q_avail.sum(dim=-1) > 1.0e-9) & (capacity > 1.0e-9)

        h_auz = torch.cat([h_au, z_u[:, None]], dim=-1)
        d_zo = _beta_from_raw(self.z_o_head(h_auz).view(-1, self.K, 2))
        z_o_sample = d_zo.mean if deterministic else d_zo.sample()
        z_o = torch.where(z_o_active[:, None], z_o_sample, torch.zeros_like(z_o_sample))

        bs_mask_np = np.asarray(context["bs_mask"], dtype=bool)
        if not np.all(bs_mask_np.any(axis=-1)):
            raise ValueError("Every categorical action mask must retain at least one action")
        bs_mask = torch.as_tensor(bs_mask_np, dtype=torch.bool, device=device)
        h_auzo = torch.cat([h_auz, z_o], dim=-1)
        d_b = _masked_categorical(self.bs_head(h_auzo), bs_mask, check_mask=False)
        bs = torch.argmax(d_b.logits, dim=-1) if deterministic else d_b.sample()
        b_oh = torch.nn.functional.one_hot(bs, num_classes=self.K + 1).float()
        d_zb = _beta_from_raw(self.z_b_head(torch.cat([h_auzo, b_oh], dim=-1)))
        z_b_active = bs > 0
        z_b_sample = d_zb.mean if deterministic else d_zb.sample()
        z_b = torch.where(z_b_active, z_b_sample, zero_b)

        # Inactive Beta components are deterministic zeros and contribute no log-probability.
        half_b = torch.full_like(z_u, 0.5)
        safe_zu = torch.where(z_u_active, z_u, half_b)
        safe_zo = torch.where(z_o_active[:, None], z_o, torch.full_like(z_o, 0.5))
        safe_zb = torch.where(z_b_active, z_b, half_b)
        logp = (
            d_i.log_prob(isac) + d_u.log_prob(uav)
            + torch.where(z_u_active, d_zu.log_prob(safe_zu), zero_b)
            + torch.where(z_o_active, d_zo.log_prob(safe_zo).sum(dim=-1), zero_b)
            + d_b.log_prob(bs)
            + torch.where(z_b_active, d_zb.log_prob(safe_zb), zero_b)
        )
        value = self.critic(h).squeeze(-1)
        return {
            "isac": isac_np.astype(np.int64, copy=False),
            "uav_cpu": uav.cpu().numpy().astype(np.int64, copy=False),
            "bs_cpu": bs.cpu().numpy().astype(np.int64, copy=False),
            "z_u": z_u.cpu().numpy().astype(np.float32, copy=False),
            "z_o": z_o.cpu().numpy().astype(np.float32, copy=False),
            "z_b": z_b.cpu().numpy().astype(np.float32, copy=False),
            "logp": logp.cpu().numpy().astype(np.float32, copy=False),
            "value": value.cpu().numpy().astype(np.float32, copy=False),
            "isac_mask": isac_mask_np,
            "uav_mask": uav_masks_np,
            "bs_mask": bs_mask_np,
            "z_u_active": z_u_active.cpu().numpy(),
            "z_o_active": z_o_active.cpu().numpy(),
            "z_b_active": z_b_active.cpu().numpy(),
        }

    def evaluate_actions(self, obs: torch.Tensor, actions: dict[str, torch.Tensor],
                         masks: dict[str, torch.Tensor], active: dict[str, torch.Tensor]):
        isac = actions["isac"].long()
        uav = actions["uav_cpu"].long()
        bs = actions["bs_cpu"].long()
        z_u = actions["z_u"].float()
        z_o = actions["z_o"].float()
        z_b = actions["z_b"].float()
        h, logits_i, logits_u, raw_zu, raw_zo, logits_b, raw_zb = self._conditionals(
            obs, isac, uav, z_u, z_o, bs
        )
        d_i = _masked_categorical(logits_i, masks["isac"])
        d_u = _masked_categorical(logits_u, masks["uav"])
        d_b = _masked_categorical(logits_b, masks["bs"])
        d_zu = _beta_from_raw(raw_zu)
        d_zo = _beta_from_raw(raw_zo.view(-1, self.K, 2))
        d_zb = _beta_from_raw(raw_zb)
        zu_active = active["z_u"].bool()
        zo_active = active["z_o"].bool()
        zb_active = active["z_b"].bool()
        safe_zu = torch.where(zu_active, z_u, torch.full_like(z_u, 0.5))
        safe_zo = torch.where(zo_active[:, None], z_o, torch.full_like(z_o, 0.5))
        safe_zb = torch.where(zb_active, z_b, torch.full_like(z_b, 0.5))
        logp = (
            d_i.log_prob(isac) + d_u.log_prob(uav)
            + torch.where(zu_active, d_zu.log_prob(safe_zu), torch.zeros_like(z_u))
            + torch.where(zo_active, d_zo.log_prob(safe_zo).sum(dim=-1), torch.zeros_like(z_u))
            + d_b.log_prob(bs)
            + torch.where(zb_active, d_zb.log_prob(safe_zb), torch.zeros_like(z_b))
        )
        entropy = (
            d_i.entropy() + d_u.entropy() + d_b.entropy()
            + torch.where(zu_active, d_zu.entropy(), torch.zeros_like(z_u))
            + torch.where(zo_active, d_zo.entropy().sum(dim=-1), torch.zeros_like(z_u))
            + torch.where(zb_active, d_zb.entropy(), torch.zeros_like(z_b))
        )
        value = self.critic(h).squeeze(-1)
        return logp, entropy, value
