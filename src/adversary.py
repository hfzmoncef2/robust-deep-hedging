"""Shared interface between the data, the samplers and the hedger (the "cables").

Every sampler (GFlowNet, MCMC, importance sampling, WRAP) and both training
phases use the functions of this module, so that they all work on the same
perturbations and the same target distribution.

Notation (one window of T days):
    r_hat      clean daily returns, tensor (T,) or (B, T)
    actions    integer tensor (B, T): a_t = 0 means no shock, a_t = j >= 1 adds shocks[j]
    shocks     tensor (|J| + 1,) with shocks[0] = 0, from results/calibration.json
    n(a)       number of jumps = number of nonzero actions, at most D
    floor      a shocked day must satisfy r_hat_t + shocks[a_t] >= MIN_RETURN (-20%)

Perturbed returns (additive shocks, as in src.enumerate_paths):
    r_tilde_t = r_hat_t + shocks[a_t]

Target of the adversary (Gibbs distribution, project description):
    log R(a) = ( f(a) / f_scale - lam * n(a) ) / (lam * epsilon)     on allowed paths, -inf otherwise
    P*(a)    = R(a) / Z
where f(a) is the hedger's loss on the perturbed path and f_scale the mean
clean loss (so that lam has no unit). This is exactly the target of
src.enumerate_paths.exact_target (checked by tests/test_adversary.py).

Prior of the adversary (lam -> infinity, the hedger is ignored):
    P0(a) = exp(-n(a) / epsilon) / Z0     on allowed paths
sample_prior draws from P0 exactly and returns log P0(a).

Sampler interface: every sampler returns a `Samples` tuple,
    actions  (B, T)  one perturbation per row of r_hat
    log_prob (B,)    log-probability under the sampler, or None if unknown (MCMC, WRAP)
    weights  (B,)    importance weights, or None for equal weights
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, NamedTuple, Optional

import torch

from src.enumerate_paths import MIN_RETURN

LossFn = Callable[[torch.Tensor], torch.Tensor]   # returns (B, T) -> per-path loss (B,)


class Samples(NamedTuple):
    actions: torch.Tensor
    log_prob: Optional[torch.Tensor] = None
    weights: Optional[torch.Tensor] = None


# ----------------------------------------------------------------------------------
# Perturbations
# ----------------------------------------------------------------------------------

def _as_batch(r_hat: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Broadcast r_hat (T,) or (B, T) to the shape (B, T) of actions."""
    if actions.ndim != 2:
        raise ValueError("actions must have shape (B, T)")
    if r_hat.shape[-1] != actions.shape[1]:
        raise ValueError(f"r_hat has {r_hat.shape[-1]} days but actions have {actions.shape[1]}")
    return r_hat.expand(actions.shape) if r_hat.ndim == 1 else r_hat


def apply_shocks(r_hat: torch.Tensor, actions: torch.Tensor, shocks: torch.Tensor) -> torch.Tensor:
    """Perturbed returns r_hat_t + shocks[a_t], shape (B, T). Action 0 leaves the day unchanged."""
    r = _as_batch(r_hat, actions)
    return r + shocks.to(r.dtype)[actions]


def n_jumps(actions: torch.Tensor) -> torch.Tensor:
    """Number of jumps n(a) of each path, shape (B,)."""
    return (actions != 0).sum(dim=1)


def is_allowed(r_hat: torch.Tensor, actions: torch.Tensor, shocks: torch.Tensor, D: int) -> torch.Tensor:
    """True for the paths with at most D jumps whose shocked days stay above MIN_RETURN, shape (B,)."""
    r = _as_batch(r_hat, actions)
    floor_ok = (actions == 0) | (r + shocks.to(r.dtype)[actions] >= MIN_RETURN)
    return floor_ok.all(dim=1) & (n_jumps(actions) <= D)


def allowed_jumps_per_day(r_hat: torch.Tensor, shocks: torch.Tensor) -> torch.Tensor:
    """Boolean (B, T, |J|): jump j (1-based in shocks) is allowed on day t by the floor."""
    r = r_hat if r_hat.ndim == 2 else r_hat[None]
    return r[:, :, None] + shocks.to(r.dtype)[None, None, 1:] >= MIN_RETURN


# ----------------------------------------------------------------------------------
# Target of the adversary
# ----------------------------------------------------------------------------------

@dataclass
class Target:
    """Everything a sampler needs to know about the adversary's target P*.

    loss_fn   per-path loss of the CURRENT hedger, e.g. hedger.loss (PL^2 today, CVaR term later)
    f_scale   mean clean loss, from loss_scale(loss_fn, r_clean)
    lam       penalty of the Wasserstein term (lam -> infinity gives the prior P0)
    """

    shocks: torch.Tensor
    D: int
    epsilon: float
    lam: float
    loss_fn: LossFn
    f_scale: float = 1.0

    def __post_init__(self):
        self.shocks = torch.as_tensor(self.shocks)
        if float(self.shocks[0]) != 0.0:
            raise ValueError("shocks[0] must be 0 (action 0 = no shock)")
        if self.D < 0 or self.epsilon <= 0 or self.lam <= 0 or self.f_scale <= 0:
            raise ValueError("need D >= 0 and epsilon, lam, f_scale > 0")

    @classmethod
    def from_calibration(cls, loss_fn: LossFn, lam: float, f_scale: float = 1.0, cal: Optional[dict] = None,
                         dtype=torch.float32) -> "Target":
        """Build the target from results/calibration.json (shocks, D, epsilon)."""
        if cal is None:
            from src.jumps import load_calibration
            cal = load_calibration()
        return cls(torch.tensor(cal["shocks"], dtype=dtype), int(cal["D"]), float(cal["epsilon"]["epsilon"]),
                   float(lam), loss_fn, float(f_scale))

    def apply(self, r_hat: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return apply_shocks(r_hat, actions, self.shocks)

    def allowed(self, r_hat: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return is_allowed(r_hat, actions, self.shocks, self.D)

    def log_reward(self, r_hat: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """log R(a) = (f(a)/f_scale - lam n(a)) / (lam eps), -inf on forbidden paths, shape (B,).

        Same signature as the log_reward_fn of src.samplers.gflownet.train.
        """
        ok = self.allowed(r_hat, actions)
        safe_actions = torch.where(ok[:, None], actions, torch.zeros_like(actions))  # keep returns > -1
        with torch.no_grad():
            f = self.loss_fn(self.apply(r_hat, safe_actions))
        n = n_jumps(actions).to(f.dtype)
        log_r = (f / self.f_scale - self.lam * n) / (self.lam * self.epsilon)
        return torch.where(ok, log_r, torch.full_like(log_r, -math.inf))

    def sample_prior(self, r_hat: torch.Tensor, generator: Optional[torch.Generator] = None) -> Samples:
        return sample_prior(r_hat, self.shocks, self.D, self.epsilon, generator)

    def prior_log_prob(self, r_hat: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return prior_log_prob(r_hat, actions, self.shocks, self.D, self.epsilon)


def loss_scale(loss_fn: LossFn, r_clean: torch.Tensor) -> float:
    """f_scale = mean loss of the hedger on clean (unperturbed) paths."""
    with torch.no_grad():
        value = float(loss_fn(r_clean).mean())
    if not value > 0:
        raise ValueError("the mean clean loss must be positive to normalize f")
    return value


# ----------------------------------------------------------------------------------
# Prior P0(a) ∝ exp(-n(a)/epsilon): exact sampling by dynamic programming
# ----------------------------------------------------------------------------------

def _prior_tables(r_hat: torch.Tensor, shocks: torch.Tensor, D: int, epsilon: float):
    """Allowed jumps per day m (B, T, |J|) and log Z_t(b): log of the prior mass of days t..T-1 with budget b.

    Z_T(b) = 1,  Z_t(b) = Z_{t+1}(b) + m_t * w * Z_{t+1}(b - 1),  w = exp(-1/epsilon).
    """
    r = (r_hat if r_hat.ndim == 2 else r_hat[None]).to(torch.float64)
    allowed = allowed_jumps_per_day(r, shocks.to(torch.float64))
    m = allowed.sum(dim=2).to(torch.float64)                       # (B, T)
    B, T = m.shape
    log_w = -1.0 / epsilon
    log_z = torch.zeros(B, T + 1, D + 1, dtype=torch.float64)       # log_z[:, T, :] = 0
    neg_inf = torch.full((B,), -math.inf, dtype=torch.float64)
    for t in range(T - 1, -1, -1):
        for b in range(D + 1):
            jump = torch.log(m[:, t]) + log_w + log_z[:, t + 1, b - 1] if b > 0 else neg_inf
            log_z[:, t, b] = torch.logaddexp(log_z[:, t + 1, b], jump)
    return allowed, log_z


def sample_prior(r_hat: torch.Tensor, shocks: torch.Tensor, D: int, epsilon: float,
                 generator: Optional[torch.Generator] = None) -> Samples:
    """Exact draws from P0(a) ∝ exp(-n(a)/epsilon) on the allowed paths, one per row of r_hat (B, T).

    Returns Samples(actions (B, T), log_prob = log P0(a) (B,)).
    """
    allowed, log_z = _prior_tables(r_hat, shocks, D, epsilon)
    B, T, _ = allowed.shape
    actions = torch.zeros(B, T, dtype=torch.long)
    budget = torch.full((B,), D, dtype=torch.long)
    rows = torch.arange(B)
    for t in range(T):
        stay = log_z[rows, t + 1, budget] - log_z[rows, t, budget]                     # log P(no jump | b)
        p_jump = 1.0 - stay.exp()
        jump = (torch.rand(B, generator=generator, dtype=torch.float64) < p_jump) & (budget > 0)
        if jump.any():
            choice = torch.multinomial(allowed[jump, t].to(torch.float64), 1, generator=generator).squeeze(1)
            actions[jump, t] = choice + 1
        budget = budget - jump.long()
    log_prob = -n_jumps(actions).to(torch.float64) / epsilon - log_z[:, 0, D]
    return Samples(actions, log_prob.to(r_hat.dtype))


def prior_log_prob(r_hat: torch.Tensor, actions: torch.Tensor, shocks: torch.Tensor, D: int,
                   epsilon: float) -> torch.Tensor:
    """log P0(a) for given actions (B, T); -inf on forbidden paths."""
    r = _as_batch(r_hat, actions)
    _, log_z = _prior_tables(r, shocks, D, epsilon)
    log_p = -n_jumps(actions).to(torch.float64) / epsilon - log_z[:, 0, D]
    ok = is_allowed(r, actions, shocks, D)
    log_p = torch.where(ok, log_p, torch.full_like(log_p, -math.inf))
    return log_p.to(r.dtype)


# ----------------------------------------------------------------------------------
# Data as tensors
# ----------------------------------------------------------------------------------

def load_returns(split: str, scenario: str = "wrap_only", seed: int = 42, dtype=torch.float32) -> torch.Tensor:
    """Simulated returns of a split ('train', 'val', 'test_near', 'test_far') as a tensor (N, 30)."""
    from src.simulate import load_split
    return torch.as_tensor(load_split(split, scenario, seed)["returns"], dtype=dtype)


def load_real_returns(period: str, stride: int = 1, dtype=torch.float32) -> torch.Tensor:
    """Real S&P 500 windows of 30 days of a period of src.data.PERIODS ('test_2008', ...), tensor (N, 30)."""
    from src.data import daily_returns, download_prices, make_windows
    windows, _ = make_windows(daily_returns(download_prices()), period, stride=stride)
    return torch.as_tensor(windows, dtype=dtype)
