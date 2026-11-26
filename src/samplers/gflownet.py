"""GFlowNet sampler for the adversarial shocks.

The shocks a_1, ..., a_T are built in chronological order, so every path has a
single construction sequence and no backward policy is needed (fixed-order
GFlowNet, Section 5 of the project description).
"""

import torch
from torch import nn

MIN_RETURN = -0.20  # a shocked daily return r_hat_t + a_t cannot fall below -20%


def allowed_mask(r_hat_t, shocks, budget_left):
    """Boolean mask (B, n_actions) of the actions allowed on day t.

    Action 0 (no shock) is always allowed. Jump j is allowed only if some
    budget is left and r_hat_t + j >= -20%.
    """
    jump_ok = (r_hat_t[:, None] + shocks[None, 1:] >= MIN_RETURN) & (
        budget_left[:, None] > 0
    )
    no_shock = torch.ones_like(jump_ok[:, :1])
    return torch.cat([no_shock, jump_ok], dim=1)


class GFlowNet(nn.Module):
    """Policy p_omega(a_t | s_{t-1}) and head b_omega(z_hat) that learns log Z.

    State on day t: the historical window r_hat / r_scale (T values), the one-hot
    of the shocks already chosen (zeros for future days), t / T and the budget
    left / D. Dividing by r_scale (a typical daily move, 1%) puts the returns on
    the same scale as the one-hot inputs, otherwise the network barely tells
    windows apart.
    """

    def __init__(self, T, shocks, D, hidden=64, r_scale=0.01):
        super().__init__()
        self.T, self.D, self.r_scale = T, D, r_scale
        self.register_buffer("shocks", torch.as_tensor(shocks, dtype=torch.float32))
        n_actions = len(shocks)
        state_dim = T + T * n_actions + 2
        self.policy = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )
        self.log_z_net = nn.Sequential(
            nn.Linear(T, hidden), nn.ReLU(), nn.Linear(hidden, 1)
        )

    def log_z(self, r_hat):
        """b_omega(z_hat): estimate of log Z for each window, shape (B,)."""
        return self.log_z_net(r_hat / self.r_scale).squeeze(-1)


def rollout(model, r_hat, actions=None, explore=0.0):
    """Build shock paths day by day and return (actions, log P_omega(actions)).

    r_hat: (B, T) historical returns. Without `actions`, paths are sampled;
    with `actions` (B, T), they are followed as given, which gives the exact
    log-probability of any path. `explore` mixes a uniform choice over the
    allowed actions into sampling only: log_pf always uses the policy itself.
    A forbidden action gets log-probability -inf.
    """
    B, T = r_hat.shape
    n_actions = len(model.shocks)
    chosen = torch.zeros(B, T, n_actions, device=r_hat.device)
    budget_left = torch.full((B,), model.D, device=r_hat.device)
    out = torch.zeros(B, T, dtype=torch.long, device=r_hat.device)
    log_pf = torch.zeros(B, device=r_hat.device)
    for t in range(T):
        state = torch.cat(
            [
                r_hat / model.r_scale,
                chosen.flatten(1),
                torch.full((B, 1), t / T, device=r_hat.device),
                budget_left[:, None] / model.D,
            ],
            dim=1,
        )
        mask = allowed_mask(r_hat[:, t], model.shocks, budget_left)
        logits = model.policy(state).masked_fill(~mask, float("-inf"))
        log_p = torch.log_softmax(logits, dim=1)
        if actions is None:
            uniform = mask / mask.sum(dim=1, keepdim=True)
            probs = (1 - explore) * log_p.exp() + explore * uniform
            a = torch.multinomial(probs.detach(), 1).squeeze(1)
        else:
            a = actions[:, t]
        log_pf = log_pf + log_p.gather(1, a[:, None]).squeeze(1)
        out[:, t] = a
        chosen[torch.arange(B), t, a] = 1.0
        budget_left = budget_left - (a != 0).long()
    return out, log_pf


def tb_loss(log_z, log_pf, log_r):
    """Trajectory balance: mean over the batch of (b + log P_omega(a) - log R(a))^2."""
    return ((log_z + log_pf - log_r) ** 2).mean()


def train(
    model,
    r_hats,
    log_reward_fn,
    steps=2000,
    batch_size=64,
    lr=1e-3,
    lr_log_z=1e-2,
    explore=0.1,
):
    """Train the GFlowNet with trajectory balance on the windows r_hats (N, T).

    log_reward_fn(r_hat, actions) returns log R(a) for each path, shape (B,).
    Each step draws batch_size windows with replacement, samples one path per
    window, and takes one Adam step. Returns the list of losses.
    """
    optimizer = torch.optim.Adam(
        [
            {"params": model.policy.parameters(), "lr": lr},
            {"params": model.log_z_net.parameters(), "lr": lr_log_z},
        ]
    )
    losses = []
    for _ in range(steps):
        idx = torch.randint(len(r_hats), (batch_size,))
        r_hat = r_hats[idx]
        actions, log_pf = rollout(model, r_hat, explore=explore)
        with torch.no_grad():
            log_r = log_reward_fn(r_hat, actions)
        loss = tb_loss(model.log_z(r_hat), log_pf, log_r)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses
