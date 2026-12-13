"""Fixed-order GFlowNet sampler for adversarial shocks."""

import math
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


FEATURES = ("raw", "local")


def _norm_cdf(x):
    return 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def _norm_pdf(x):
    return torch.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def bs_call(log_m, v):
    """Black-Scholes call price / K at log-moneyness log(S/K) and total volatility v (zero rate)."""
    v = v.clamp_min(1e-6)
    d1 = (log_m + 0.5 * v * v) / v
    return torch.exp(log_m) * _norm_cdf(d1) - _norm_cdf(d1 - v)


def local_features(r_t, log_m, t, T, budget_left, D, shocks, vol, r_scale, mask):
    """Hedging-aware state of day t (all windows of the batch at once).

    The danger of a jump on day t depends on where the price is and on how much time
    is left, through the option's convexity: a delta-hedged call loses about
    C(S') - C(S) - delta (S' - S) when the price jumps from S to S'. These quantities
    are the same function of (moneyness, time left) for every window, so one network
    can learn them once for all windows (amortization), instead of rebuilding the
    price path from the raw returns.

    Features: today's clean return, log-moneyness before today, time left, Black-Scholes
    delta and dollar gamma, the Black-Scholes replication error of each jump of the
    set (0 where the jump is not allowed), the budget left and the share of budget used.
    """
    left = T - t  # days to maturity, today included
    v_now = vol * math.sqrt(left)
    v_next = vol * math.sqrt(max(left - 1, 0))
    v_now_t = torch.full_like(log_m, v_now)
    d1 = (log_m + 0.5 * v_now ** 2) / v_now
    delta = _norm_cdf(d1)
    gamma = (_norm_pdf(d1) / v_now).clamp(max=10.0)  # S * Gamma, in units of 1 / (S/K)
    m_clean = log_m + torch.log1p(r_t)
    m_jump = log_m[:, None] + torch.log1p((r_t[:, None] + shocks[None, 1:]).clamp_min(-0.999))
    v_next_t = torch.full_like(log_m, v_next)
    c_clean = bs_call(m_clean, v_next_t)
    c_jump = bs_call(m_jump, v_next_t[:, None])
    error = (c_jump - c_clean[:, None]) - delta[:, None] * (torch.exp(m_jump) - torch.exp(m_clean)[:, None])
    error = torch.where(mask[:, 1:], error / r_scale, torch.zeros_like(error))
    used = (D - budget_left).to(log_m.dtype) / max(D, 1)
    return torch.cat([
        (r_t / r_scale)[:, None],
        (log_m / (vol * math.sqrt(T)))[:, None],
        torch.full_like(log_m, left / T)[:, None],
        delta[:, None],
        gamma[:, None] / 10.0,
        error,
        (budget_left.to(log_m.dtype) / max(D, 1))[:, None],
        used[:, None],
    ], dim=1)


class GFlowNet(nn.Module):
    """Conditional forward policy and independent log-normalizer network."""

    def __init__(self, T, shocks, D, hidden=64, r_scale=0.01,
                 *, dtype=None, device=None, features="raw", log_s0_over_k=0.0, vol=None):
        """features="raw": the state is the window, the one-hot past actions, t/T and the budget.
        features="local": the window plus local_features (moneyness, time left, Black-Scholes
        delta, gamma and replication error of each jump). log_s0_over_k = log(S0/K); vol is
        the daily volatility of the Black-Scholes features (default r_scale).
        """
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
        if features not in FEATURES:
            raise ValueError(f'features must be one of {FEATURES}')
        self.T, self.D, self.r_scale = T, D, float(r_scale)
        self.features = features
        self.log_s0_over_k = float(log_s0_over_k)
        self.vol = float(r_scale if vol is None else vol)
        self.register_buffer('shocks', shocks.clone())
        n_actions = shocks.numel()
        if features == "raw":
            state_dim = T + T * n_actions + 2
        else:
            state_dim = T + 5 + (n_actions - 1) + 2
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
    local = getattr(model, 'features', 'raw') == 'local'
    log_m = r_hat.new_full((B,), getattr(model, 'log_s0_over_k', 0.0))  # log(S_t / K) before day t
    for t in range(T):
        mask = allowed_mask(r_hat[:, t], model.shocks, budget_left)
        if local:
            state = torch.cat([
                r_hat / model.r_scale,
                local_features(r_hat[:, t], log_m, t, T, budget_left, model.D, model.shocks,
                               model.vol, model.r_scale, mask),
            ], dim=1)
        else:
            state = torch.cat([
                r_hat / model.r_scale,
                chosen.flatten(1),
                r_hat.new_full((B, 1), t / T),
                budget_left[:, None].to(r_hat.dtype) / max(model.D, 1),
            ], dim=1)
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
        if local:
            log_m = log_m + torch.log1p(r_hat[:, t] + model.shocks[a])
    return out, log_pf


def tb_loss(log_z, log_pf, log_r):
    """Mean squared trajectory-balance residual."""
    return ((log_z + log_pf - log_r) ** 2).mean()


def tempered(log_r, actions, epsilon, beta):
    """log R of the same target at the temperature lam*eps / beta (beta <= 1 is hotter).

    With lam = temp / eps, log R = f / (f_scale * temp) - n(a) / eps: the temperature
    only scales the loss term, the jump penalty n / eps stays. So the hotter target
    is beta * (log R + n / eps) - n / eps. beta = 1 gives log R back.
    """
    if beta == 1:
        return log_r
    n = (actions != 0).sum(dim=1).to(log_r.dtype)
    return beta * (log_r + n / epsilon) - n / epsilon


def anneal_beta(u, temp_start, temp_end):
    """beta at progress u in [0, 1]: temperature geometric from temp_start to temp_end."""
    u = min(max(float(u), 0.0), 1.0)
    return (temp_end / temp_start) ** (1.0 - u)


class ReplayBuffer:
    """The k best distinct paths found so far for each training window, ranked by log R.

    The adversary's target can put most of its mass on one path out of thousands
    (two crashes just before maturity). On-policy exploration rarely finds it, and
    when it does, a single gradient step forgets it. Replaying the best paths found
    keeps them in the trajectory-balance loss. TB is valid off-policy: its minimum
    (log Z + log P_F(a) = log R(a) for every a) does not depend on which paths are
    used to train, as long as the on-policy samples keep covering every path.
    The stored log R are those of the true target (beta = 1).
    """

    def __init__(self, n_windows, T, k=4, device=None):
        if not isinstance(k, int) or k < 1:
            raise ValueError('k must be a positive integer')
        self.k = k
        self.actions = torch.zeros(n_windows, k, T, dtype=torch.long, device=device)
        self.log_r = torch.full((n_windows, k), float('-inf'), dtype=torch.float64, device=device)

    def add(self, idx, actions, log_r):
        """Insert each (window idx, path, log R) if it is new and beats the window's worst entry."""
        for i, a, v in zip(idx.tolist(), actions, log_r.double().tolist()):
            if v == float('-inf'):
                continue
            same = (self.actions[i] == a).all(dim=1) & torch.isfinite(self.log_r[i])
            if same.any():
                self.log_r[i, same] = v  # rescored path: keep the latest log R
                continue
            worst = int(self.log_r[i].argmin())
            if v > self.log_r[i, worst]:
                self.actions[i, worst] = a
                self.log_r[i, worst] = v

    def sample(self, n):
        """n uniform draws among the stored (window, path) pairs. Returns idx, actions, log R."""
        filled = torch.isfinite(self.log_r).nonzero()
        if len(filled) == 0:
            return None
        pick = filled[torch.randint(len(filled), (n,), device=filled.device)]
        w, j = pick[:, 0], pick[:, 1]
        return w, self.actions[w, j], self.log_r[w, j]


def mh_refine(r_hat, actions, log_r, log_reward_fn, shocks, D, n_steps, swap_prob=0.2):
    """n_steps Metropolis-Hastings steps on P* from the given paths, all rows in parallel.

    Same symmetric proposal as the MCMC baseline (change one day, or swap two days),
    so a move is accepted with probability min(1, R(a') / R(a)); paths the GFlowNet
    forbids (more than D jumps, a shocked day below MIN_RETURN) get log R = -inf
    and are always rejected. Starting from the GFlowNet's own samples,
    the chains climb towards the high-reward paths the policy has not found yet.
    Returns the best path visited by each chain, its log R, and the number of
    log_reward evaluations (one per row and step).
    """
    from src.samplers.phase2 import MCMCSampler  # lazy: phase2 imports this module

    proposal = MCMCSampler(n_steps, swap_prob)
    a, lr = actions.clone(), log_r.clone()
    best_a, best_lr = a.clone(), lr.clone()
    for _ in range(n_steps):
        candidate = proposal.propose(a, len(shocks))
        perturbed = r_hat + shocks.to(r_hat.dtype)[candidate]
        ok = ((candidate == 0) | ((perturbed >= MIN_RETURN) & (perturbed > -1))).all(dim=1)
        ok &= (candidate != 0).sum(dim=1) <= D
        with torch.no_grad():
            lr_c = torch.as_tensor(log_reward_fn(r_hat, candidate), device=lr.device).to(lr.dtype)
        lr_c = lr_c.masked_fill(~ok, float('-inf'))
        accept = torch.log(torch.rand(len(a), dtype=lr.dtype, device=lr.device)) < lr_c - lr
        a = torch.where(accept[:, None], candidate, a)
        lr = torch.where(accept, lr_c, lr)
        better = lr > best_lr
        best_a[better], best_lr[better] = a[better], lr[better]
    return best_a, best_lr, len(a) * n_steps


def tb_step(model, optimizer, r_hats, log_reward_fn, batch_size, explore=0.1,
            buffer=None, replay_frac=0.0, beta=1.0, epsilon=None, rescore=False,
            mcmc_rows=0, mcmc_steps=0, pool=None):
    """One trajectory-balance step. Returns (loss, number of log_reward evaluations).

    pool: optional tensor of window indices; the on-policy windows are drawn from it
    (default: from all of r_hats).

    On-policy part: batch_size * (1 - replay_frac) windows drawn at random, one path
    each from the policy mixed with `explore` uniform actions. Replay part: paths from
    `buffer`, whose stored log R are reused (frozen hedger) or recomputed (rescore=True,
    when the hedger changes). With beta < 1 the loss uses the hotter target tempered().
    MCMC filling (needs buffer): mcmc_rows of the on-policy paths start mcmc_steps
    Metropolis-Hastings steps on P* (mh_refine), and the best path of each chain goes
    into the buffer. Its log R evaluations are counted (mcmc_rows * mcmc_steps).
    """
    if beta != 1 and epsilon is None:
        raise ValueError('annealing (beta != 1) needs epsilon')
    device = r_hats.device
    n_rep = int(round(batch_size * replay_frac)) if buffer is not None else 0
    n_on = batch_size - n_rep
    if pool is None:
        idx = torch.randint(len(r_hats), (n_on,), device=device)
    else:
        idx = pool[torch.randint(len(pool), (n_on,), device=device)]
    actions, log_pf = rollout(model, r_hats[idx], explore=explore)
    with torch.no_grad():
        log_r = torch.as_tensor(log_reward_fn(r_hats[idx], actions), device=device)
    if log_r.shape != (n_on,) or not torch.isfinite(log_r).all():
        raise ValueError('log_reward_fn must return one finite log reward per path')
    n_eval = n_on
    if buffer is not None:
        buffer.add(idx, actions, log_r)
        if mcmc_rows > 0 and mcmc_steps > 0:
            m = min(mcmc_rows, n_on)
            best_a, best_lr, n_mh = mh_refine(r_hats[idx[:m]], actions[:m], log_r[:m], log_reward_fn,
                                              model.shocks, model.D, mcmc_steps)
            buffer.add(idx[:m], best_a, best_lr)
            n_eval += n_mh
        replay = buffer.sample(n_rep) if n_rep > 0 else None
        if replay is not None:
            idx_rep, act_rep, log_r_rep = replay
            if rescore:
                with torch.no_grad():
                    log_r_rep = torch.as_tensor(log_reward_fn(r_hats[idx_rep], act_rep), device=device)
                n_eval += n_rep
                buffer.add(idx_rep, act_rep, log_r_rep)
            _, log_pf_rep = rollout(model, r_hats[idx_rep], actions=act_rep)
            idx = torch.cat([idx, idx_rep])
            actions = torch.cat([actions, act_rep])
            log_r = torch.cat([log_r, log_r_rep.to(log_r.dtype)])
            log_pf = torch.cat([log_pf, log_pf_rep])
    log_r = tempered(log_r, actions, epsilon, beta)
    loss = tb_loss(model.log_z(r_hats[idx]), log_pf, log_r)
    if not torch.isfinite(loss):
        raise FloatingPointError('Non-finite trajectory balance loss')
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item(), n_eval


def train(model, r_hats, log_reward_fn, steps=2000, batch_size=64,
          lr=1e-3, lr_log_z=1e-2, explore=0.1, *, replay_k=0, replay_frac=0.5,
          anneal_from=None, temp=None, epsilon=None, anneal_frac=0.5, explore_end=None,
          mcmc_rows=0, mcmc_steps=0):
    """Train with one sampled path per window occurrence and return loss history.

    log_reward_fn must return one finite log reward per sampled path.
    Number of evaluated paths: steps * batch_size without replay; with replay
    (replay_k > 0) only the on-policy part is evaluated, steps * (batch_size - replayed).

    Exploration aids, off by default:
      replay_k     keep the replay_k best paths of each window and replay them
                   (fraction replay_frac of each batch), see ReplayBuffer
      anneal_from  start from the hotter target at temperature anneal_from and cool
                   geometrically to temp (= lam * eps) over the first anneal_frac of
                   the steps; needs temp and epsilon
      explore_end  explore decreases linearly from explore to explore_end over the
                   same steps (default: constant explore)
      mcmc_rows, mcmc_steps  fill the buffer with Metropolis-Hastings chains started
                   from mcmc_rows of the sampled paths (see tb_step); needs replay_k
    """
    for name, value in [('steps', steps), ('batch_size', batch_size)]:
        if not isinstance(value, int) or value <= 0:
            raise ValueError(f'{name} must be a positive integer')
    for name, value in [('lr', lr), ('lr_log_z', lr_log_z)]:
        if not isfinite(float(value)) or value <= 0:
            raise ValueError(f'{name} must be finite and positive')
    for name, value in [('explore', explore), ('explore_end', explore_end), ('replay_frac', replay_frac)]:
        if value is not None and (not isfinite(float(value)) or not 0 <= value <= 1):
            raise ValueError(f'{name} must be in [0, 1]')
    if not isinstance(replay_k, int) or replay_k < 0:
        raise ValueError('replay_k must be a non-negative integer')
    if mcmc_rows and mcmc_steps and not replay_k:
        raise ValueError('MCMC filling needs a replay buffer (replay_k > 0)')
    if anneal_from is not None and (temp is None or epsilon is None or anneal_from < temp):
        raise ValueError('annealing needs temp, epsilon and anneal_from >= temp')
    r_hats = model._returns(r_hats)
    model.train()
    optimizer = torch.optim.Adam([
        {'params': model.policy.parameters(), 'lr': lr},
        {'params': model.log_z_net.parameters(), 'lr': lr_log_z},
    ])
    buffer = ReplayBuffer(len(r_hats), model.T, replay_k, r_hats.device) if replay_k else None
    explore_end = explore if explore_end is None else explore_end
    n_anneal = max(1, int(anneal_frac * steps))
    losses = []
    for step in range(steps):
        u = step / n_anneal
        beta = anneal_beta(u, anneal_from, temp) if anneal_from is not None else 1.0
        eps_t = explore + (explore_end - explore) * min(u, 1.0)
        loss, _ = tb_step(model, optimizer, r_hats, log_reward_fn, batch_size, eps_t,
                          buffer, replay_frac, beta, epsilon, mcmc_rows=mcmc_rows, mcmc_steps=mcmc_steps)
        losses.append(loss)
    return losses
