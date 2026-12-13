"""Samplers for robust training (phase 2): GFlowNet, MCMC and projected WRAP behind the Sampler interface.

Each one only talks to the adversary through a src.adversary.Target, whose
loss_fn is the loss of the hedger being trained, so the adversary follows the
hedger at every step:

    GFlowNetSampler  amortized policy, warm-started on the ERM hedger, then a few
                     trajectory-balance steps after each hedger update (update()).
    MCMCSampler      one Metropolis-Hastings chain per row, started at the clean path,
                     same symmetric proposal as src.samplers.mcmc (single-day change or swap).
    WRAPSampler      projected WRAP: first-order scores of each jump, the D best positive
                     days (same rule as src.samplers.wrap.projected_wrap). Deterministic.

Every sampler counts its hedger evaluations in n_loss_evaluations (one per path
scored), so the methods can be compared at equal cost.
"""

import math

import torch

from src.adversary import Samples, allowed_jumps_per_day
from src.samplers.base import Sampler
from src.samplers.gflownet import GFlowNet, ReplayBuffer, anneal_beta, rollout, tb_loss, tb_step


class MCMCSampler(Sampler):
    """n_steps Metropolis-Hastings transitions per row, all rows in parallel, from the zero path.

    Rows that repeat the same window are independent chains. The proposal changes
    one day to one of the other actions (probability 1 - swap_prob) or swaps two
    days (probability swap_prob); both moves are symmetric, so the acceptance
    probability is min(1, R(a') / R(a)). Forbidden proposals have log R = -inf and
    are always rejected.
    """

    def __init__(self, n_steps=50, swap_prob=0.2):
        if n_steps < 1 or not 0 <= swap_prob < 1:
            raise ValueError("need n_steps >= 1 and 0 <= swap_prob < 1")
        self.n_steps, self.swap_prob = int(n_steps), float(swap_prob)
        self.n_loss_evaluations = 0

    def propose(self, a, n_actions):
        B, T = a.shape
        rows = torch.arange(B)
        out = a.clone()
        i = torch.randint(T, (B,))
        swap = (torch.rand(B) < self.swap_prob) if T > 1 else torch.zeros(B, dtype=torch.bool)
        one = rows[~swap]                                       # change one day to another action
        v = torch.randint(n_actions - 1, (len(one),))
        out[one, i[one]] = v + (v >= a[one, i[one]]).long()
        two = rows[swap]                                        # swap two different days
        j = (i[two] + torch.randint(1, max(T, 2), (len(two),))) % T
        out[two, i[two]] = a[two, j]
        out[two, j] = a[two, i[two]]
        return out

    def sample(self, r_hat, target):
        B, _ = r_hat.shape
        n_actions = len(target.shocks)
        a = torch.zeros(r_hat.shape, dtype=torch.long)
        log_r = target.log_reward(r_hat, a)
        for _ in range(self.n_steps):
            candidate = self.propose(a, n_actions)
            log_r_c = target.log_reward(r_hat, candidate)
            accept = torch.log(torch.rand(B, dtype=log_r.dtype)) < log_r_c - log_r
            a = torch.where(accept[:, None], candidate, a)
            log_r = torch.where(accept, log_r_c, log_r)
        self.n_loss_evaluations += B * (self.n_steps + 1)
        return Samples(a)


class WRAPSampler(Sampler):
    """Projected WRAP: score of jump j on day t = grad_t f * shocks[j] / f_scale - lam.

    Keeps, on at most D days, the best allowed jump of the days with the highest
    positive scores (ties: first jump, then earliest day), as projected_wrap.
    One gradient and one loss evaluation per distinct window.
    """

    def __init__(self):
        self.n_loss_evaluations = 0

    def sample(self, r_hat, target):
        windows, inverse = torch.unique(r_hat, dim=0, return_inverse=True)
        with torch.enable_grad():
            x = windows.detach().clone().requires_grad_(True)
            (grad,) = torch.autograd.grad(target.loss_fn(x).sum(), x)
        scores = grad.double()[:, :, None] / target.f_scale * target.shocks[1:].double() - target.lam
        scores = scores.masked_fill(~allowed_jumps_per_day(windows, target.shocks), -math.inf)
        best_scores, best_jumps = scores.max(dim=2)                                   # (U, T)
        days = torch.argsort(best_scores, dim=1, descending=True, stable=True)[:, : target.D]
        keep = best_scores.gather(1, days) > 0
        actions = torch.zeros(windows.shape, dtype=torch.long)
        rows = torch.arange(len(windows))[:, None].expand_as(days)
        actions[rows[keep], days[keep]] = best_jumps.gather(1, days)[keep] + 1
        self.n_loss_evaluations += 2 * len(windows)
        return Samples(actions[inverse])


def _groups(r_hat):
    """Index of the window of each row (rows that repeat the same window share it)."""
    _, inverse = torch.unique(r_hat, dim=0, return_inverse=True)
    return inverse


def group_softmax(log_w, r_hat):
    """Weights exp(log_w) normalized to sum to 1 within each window of r_hat."""
    g = _groups(r_hat)
    n_groups = int(g.max()) + 1
    finite = torch.isfinite(log_w)
    safe = torch.where(finite, log_w, torch.full_like(log_w, -torch.inf))
    top = torch.full((n_groups,), -torch.inf, dtype=log_w.dtype).scatter_reduce(0, g, safe, "amax")
    w = torch.where(finite, torch.exp(safe - top[g]), torch.zeros_like(log_w))
    total = torch.zeros(n_groups, dtype=log_w.dtype).index_add(0, g, w)
    return w / total[g]


def effective_sample_size(weights, r_hat):
    """Sum over windows of 1 / sum(w^2): equals the number of rows for uniform weights."""
    g = _groups(r_hat)
    n_groups = int(g.max()) + 1
    sq = torch.zeros(n_groups, dtype=weights.dtype).index_add(0, g, weights * weights)
    return (1.0 / sq).sum()


class GFlowNetSampler(Sampler):
    """Amortized GFlowNet adversary, trained by trajectory balance on target.log_reward.

    The first call trains it for pretrain_steps against the current (ERM) hedger;
    then update() does steps_per_update steps against the hedger being trained.
    Training windows are drawn from `windows` (the training split). sample() uses
    the policy without exploration and returns its exact log-probabilities.

    Exploration aids (src.samplers.gflownet), off by default:
      replay_k     keep the replay_k best paths of each training window and replay them
                   (fraction replay_frac of each batch). During pretraining (ERM hedger
                   frozen) their stored log R are reused; in update() they are scored
                   again against the current hedger, so the cost per step stays batch_size.
      anneal_from  pretraining starts from the target at temperature anneal_from and cools
                   to lam * eps over its first half; update() uses the true target.
      explore_end  exploration goes from explore to explore_end over the same half,
                   and stays at explore_end in update().
      focus        the steps_per_update steps are done inside sample(), on the windows
                   about to be attacked (the hedger's current batch), just before sampling
                   them; update() then does nothing (same number of steps per hedger update).
                   Windows outside the training split (e.g. validation) are not trained on.
      mcmc_rows, mcmc_steps  fill the replay buffer with Metropolis-Hastings chains
                   started from mcmc_rows on-policy paths per step (needs replay_k).

    Off by default too:
      features     "local": the policy also sees the hedging state of each day (moneyness,
                   time left, Black-Scholes delta, gamma and replication error of each jump,
                   see src.samplers.gflownet.local_features); log_s0_over_k = log(S0/K).
      reweight     self-normalized importance weights w ~ R(a) / q(a) within each window,
                   q being the policy's exact probability: the samples are corrected
                   towards P*. Costs one hedger evaluation per sampled path; the effective
                   sample size of the weights is recorded in ess (fraction of the rows).
    """

    def __init__(self, windows, hidden=128, r_scale=0.0105, lr=1e-3, lr_log_z=1e-2, explore=0.1,
                 batch_size=64, pretrain_steps=2000, steps_per_update=1,
                 replay_k=0, replay_frac=0.5, anneal_from=None, explore_end=None,
                 focus=False, mcmc_rows=0, mcmc_steps=0, features="raw", log_s0_over_k=0.0,
                 reweight=False):
        if mcmc_rows and mcmc_steps and not replay_k:
            raise ValueError("MCMC filling (mcmc_rows, mcmc_steps) needs a replay buffer (replay_k > 0)")
        self.windows = torch.as_tensor(windows)
        self.hidden, self.r_scale = hidden, r_scale
        self.lr, self.lr_log_z, self.explore = lr, lr_log_z, explore
        self.batch_size = batch_size
        self.pretrain_steps, self.steps_per_update = pretrain_steps, steps_per_update
        self.replay_k, self.replay_frac = replay_k, replay_frac
        self.anneal_from = anneal_from
        self.explore_end = explore if explore_end is None else explore_end
        self.focus, self.mcmc_rows, self.mcmc_steps = focus, mcmc_rows, mcmc_steps
        self.features, self.log_s0_over_k, self.reweight = features, log_s0_over_k, reweight
        self.ess = []  # reweight: effective sample size / rows of each sample() call
        self.pool = None  # focus: indices of the windows of the last sample() call
        self.buffer = None
        self.model = None
        self.n_loss_evaluations = 0
        self.tb_losses = []

    def _start(self, target):
        self.model = GFlowNet(self.windows.shape[1], target.shocks, target.D, hidden=self.hidden,
                              r_scale=self.r_scale, dtype=self.windows.dtype, features=self.features,
                              log_s0_over_k=self.log_s0_over_k)
        self.optimizer = torch.optim.Adam([
            {"params": self.model.policy.parameters(), "lr": self.lr},
            {"params": self.model.log_z_net.parameters(), "lr": self.lr_log_z},
        ])
        if self.replay_k:
            self.buffer = ReplayBuffer(len(self.windows), self.windows.shape[1], self.replay_k)
        if self.uses_aids():
            self.explore_steps(target, self.pretrain_steps, pretrain=True)
        else:
            self.train_steps(target, self.pretrain_steps)

    def uses_aids(self):
        return (bool(self.replay_k) or self.anneal_from is not None or self.explore_end != self.explore
                or self.focus or bool(self.mcmc_rows and self.mcmc_steps))

    def window_indices(self, r_hat):
        """Indices in self.windows of the distinct rows of r_hat (rows not found are skipped)."""
        if not hasattr(self, "_row_index"):
            w = self.windows.detach().cpu().numpy()
            self._row_index = {w[i].tobytes(): i for i in range(len(w))}
        rows = torch.unique(r_hat.detach().to(self.windows.dtype), dim=0).cpu().numpy()
        idx = [self._row_index.get(r.tobytes()) for r in rows]
        idx = [i for i in idx if i is not None]
        return torch.tensor(idx, dtype=torch.long) if idx else None

    def explore_steps(self, target, steps, pretrain):
        """Trajectory-balance steps with the exploration aids (see the class docstring)."""
        temp = target.lam * target.epsilon
        if self.anneal_from is not None and self.anneal_from < temp:
            raise ValueError(f"anneal_from ({self.anneal_from}) must be >= lam * eps ({temp:g})")
        n_anneal = max(1, steps // 2)
        self.model.train()
        with torch.enable_grad():
            for i in range(steps):
                u = min(i / n_anneal, 1.0) if pretrain else 1.0
                beta = anneal_beta(u, self.anneal_from, temp) if self.anneal_from is not None else 1.0
                explore = self.explore + (self.explore_end - self.explore) * u
                loss, n_eval = tb_step(self.model, self.optimizer, self.windows, target.log_reward,
                                       self.batch_size, explore, self.buffer, self.replay_frac,
                                       beta, target.epsilon, rescore=not pretrain,
                                       mcmc_rows=self.mcmc_rows, mcmc_steps=self.mcmc_steps,
                                       pool=None if pretrain else self.pool)
                self.tb_losses.append(loss)
                self.n_loss_evaluations += n_eval
        self.model.eval()

    def train_steps(self, target, steps):
        """Trajectory-balance steps on random training windows (gradients enabled even under no_grad)."""
        self.model.train()
        with torch.enable_grad():
            for _ in range(steps):
                r = self.windows[torch.randint(len(self.windows), (self.batch_size,))]
                actions, log_pf = rollout(self.model, r, explore=self.explore)
                with torch.no_grad():
                    log_r = target.log_reward(r, actions)
                loss = tb_loss(self.model.log_z(r), log_pf, log_r)
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite trajectory-balance loss")
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                self.tb_losses.append(loss.item())
        self.n_loss_evaluations += steps * self.batch_size
        self.model.eval()

    def sample(self, r_hat, target):
        if self.model is None:
            self._start(target)
        if self.focus:
            self.pool = self.window_indices(r_hat)
            if self.pool is not None:
                self.explore_steps(target, self.steps_per_update, pretrain=False)
        with torch.no_grad():
            actions, log_pf = rollout(self.model, r_hat)
        if not self.reweight:
            return Samples(actions, log_pf)
        with torch.no_grad():
            log_r = target.log_reward(r_hat, actions).to(log_pf.dtype)
        self.n_loss_evaluations += len(actions)
        weights = group_softmax(log_r - log_pf, r_hat)
        self.ess.append(float(effective_sample_size(weights, r_hat) / len(actions)))
        return Samples(actions, log_pf, weights)

    def update(self, target):
        if self.model is None:
            self._start(target)
        elif self.focus:
            return  # trained in sample(), on the windows being attacked
        elif self.uses_aids():
            self.explore_steps(target, self.steps_per_update, pretrain=False)
        else:
            self.train_steps(target, self.steps_per_update)
