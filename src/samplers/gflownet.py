"""Fixed-order GFlowNet sampler for adversarial shocks."""

from math import isfinite

import torch
from torch import nn
from src.enumerate_paths import MIN_RETURN


def allowed_mask(r_hat_t, shocks, budget_left):
    """Allow no shock always; jumps must respect the budget and return bounds."""
    perturbed = r_hat_t[:, None] + shocks[None, 1:]
    jump_ok = (
        (budget_left[:, None] > 0)
        & torch.isfinite(perturbed)
        & (perturbed > -1)
        & (perturbed >= MIN_RETURN)
    )
    return torch.cat([torch.ones_like(jump_ok[:, :1]), jump_ok], dim=1)


class GFlowNet(nn.Module):
    """Conditional forward policy and independent log-normalizer network."""

    def __init__(self, T, shocks, D, hidden=64, r_scale=0.01,
                 *, dtype=None, device=None):
        super().__init__()
        if not isinstance(T, int) or T < 1:
            raise ValueError('T must be a positive integer')
        if not isinstance(D, int) or not 0 <= D <= T:
            raise ValueError('Require 0 <= D <= T')
        if not isinstance(hidden, int) or hidden < 1:
            raise ValueError('hidden must be a positive integer')
        if not isfinite(float(r_scale)) or float(r_scale) <= 0:
            raise ValueError('r_scale must be finite and positive')
        shocks = torch.as_tensor(shocks, device=device).detach()
        if dtype is None:
            dtype = shocks.dtype if shocks.is_floating_point() else torch.get_default_dtype()
        if not torch.empty((), dtype=dtype).is_floating_point():
            raise TypeError('dtype must be floating point')
        shocks = shocks.to(dtype=dtype)
        if (shocks.ndim != 1 or shocks.numel() < 2
                or not torch.isfinite(shocks).all() or shocks[0] != 0
                or torch.unique(shocks).numel() != shocks.numel()):
            raise ValueError('shocks must be zero followed by distinct finite nonzero values')
        self.T, self.D, self.r_scale = T, D, float(r_scale)
        self.register_buffer('shocks', shocks.clone())
        n_actions = shocks.numel()
        state_dim = T + T * n_actions + 2
        kw = dict(dtype=dtype, device=shocks.device)
        self.policy = nn.Sequential(
            nn.Linear(state_dim, hidden, **kw), nn.ReLU(),
            nn.Linear(hidden, hidden, **kw), nn.ReLU(),
            nn.Linear(hidden, n_actions, **kw),
        )
        self.log_z_net = nn.Sequential(
            nn.Linear(T, hidden, **kw), nn.ReLU(),
            nn.Linear(hidden, 1, **kw),
        )

    def _returns(self, r_hat):
        r_hat = torch.as_tensor(r_hat, dtype=self.shocks.dtype,
                                device=self.shocks.device).detach()
        if r_hat.ndim != 2 or r_hat.shape[0] == 0 or r_hat.shape[1] != self.T:
            raise ValueError('returns must have shape (B, T), B > 0')
        if not torch.isfinite(r_hat).all() or (r_hat <= -1).any():
            raise ValueError('returns must be finite and strictly greater than -1')
        return r_hat

    def log_z(self, r_hat):
        return self.log_z_net(self._returns(r_hat) / self.r_scale).squeeze(-1)


def rollout(model, r_hat, actions=None, explore=0.0):
    """Sample paths or score given paths under the policy (not exploration mixture).

    In-range action vectors violating the mask receive log probability -inf.
    """
    if not isfinite(float(explore)) or not 0 <= explore <= 1:
        raise ValueError('explore must be in [0, 1]')
    r_hat = model._returns(r_hat)
    B, T = r_hat.shape
    n_actions = model.shocks.numel()
    device = r_hat.device
    if actions is not None:
        actions = torch.as_tensor(actions, device=device)
        if (actions.shape != (B, T) or actions.dtype not in
                (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)):
            raise ValueError('actions must be integer indices of shape (B, T)')
        actions = actions.long()
        if (actions < 0).any() or (actions >= n_actions).any():
            raise ValueError('action index out of range')
    chosen = r_hat.new_zeros(B, T, n_actions)
    budget_left = torch.full((B,), model.D, dtype=torch.long, device=device)
    out = torch.zeros(B, T, dtype=torch.long, device=device)
    log_pf = r_hat.new_zeros(B)
    rows = torch.arange(B, device=device)
    for t in range(T):
        state = torch.cat([
            r_hat / model.r_scale,
            chosen.flatten(1),
            r_hat.new_full((B, 1), t / T),
            budget_left[:, None].to(r_hat.dtype) / max(model.D, 1),
        ], dim=1)
        mask = allowed_mask(r_hat[:, t], model.shocks, budget_left)
        logits = model.policy(state).masked_fill(~mask, float('-inf'))
        log_p = torch.log_softmax(logits, dim=1)
        if actions is None:
            uniform = mask.to(r_hat.dtype) / mask.sum(dim=1, keepdim=True)
            probs = (1 - explore) * log_p.exp() + explore * uniform
            a = torch.multinomial(probs.detach(), 1).squeeze(1)
        else:
            a = actions[:, t]
        log_pf = log_pf + log_p.gather(1, a[:, None]).squeeze(1)
        out[:, t] = a
        chosen[rows, t, a] = 1.0
        budget_left = budget_left - (a != 0).long()
    return out, log_pf


def tb_loss(log_z, log_pf, log_r):
    """Mean squared trajectory-balance residual."""
    return ((log_z + log_pf - log_r) ** 2).mean()


def train(model, r_hats, log_reward_fn, steps=2000, batch_size=64,
          lr=1e-3, lr_log_z=1e-2, explore=0.1):
    """Train with one sampled path per window occurrence and return loss history.

    log_reward_fn must return one finite log reward per sampled path.
    Number of evaluated paths: steps * batch_size (if one evaluation per reward).
    """
    for name, value in [('steps', steps), ('batch_size', batch_size)]:
        if not isinstance(value, int) or value <= 0:
            raise ValueError(f'{name} must be a positive integer')
    for name, value in [('lr', lr), ('lr_log_z', lr_log_z)]:
        if not isfinite(float(value)) or value <= 0:
            raise ValueError(f'{name} must be finite and positive')
    if not isfinite(float(explore)) or not 0 <= explore <= 1:
        raise ValueError('explore must be in [0, 1]')
    r_hats = model._returns(r_hats)
    model.train()
    optimizer = torch.optim.Adam([
        {'params': model.policy.parameters(), 'lr': lr},
        {'params': model.log_z_net.parameters(), 'lr': lr_log_z},
    ])
    losses = []
    for _ in range(steps):
        idx = torch.randint(len(r_hats), (batch_size,), device=r_hats.device)
        r_hat = r_hats[idx]
        actions, log_pf = rollout(model, r_hat, explore=explore)
        with torch.no_grad():
            log_r = torch.as_tensor(log_reward_fn(r_hat, actions), device=r_hat.device)
        if log_r.shape != (batch_size,) or not torch.isfinite(log_r).all():
            raise ValueError('log_reward_fn must return one finite log reward per path')
        loss = tb_loss(model.log_z(r_hat), log_pf, log_r)
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite trajectory balance loss')
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses
