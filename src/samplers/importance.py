"""Self-normalized importance sampling for one reference return window."""
from dataclasses import dataclass
from math import isfinite, lgamma, log
from time import perf_counter
from typing import Optional

import torch

from src.enumerate_paths import MIN_RETURN


@dataclass
class ImportanceResult:
    actions: torch.Tensor             # (N, T), integer action indices
    losses: torch.Tensor              # (N,), raw squared P&L
    weights: torch.Tensor             # (N,), normalized importance weights
    unique_actions: torch.Tensor
    unique_weights: torch.Tensor
    ess: float
    n_loss_evaluations: int
    n_proposal_attempts: int
    elapsed_seconds: float

    def resample(self, n_samples: Optional[int] = None, seed=None):
        """Optional draws from the weighted empirical distribution (no new losses)."""
        n = len(self.actions) if n_samples is None else n_samples
        if not isinstance(n, int) or n <= 0:
            raise ValueError('n_samples must be a positive integer')
        generator = torch.Generator(device='cpu')
        generator.seed() if seed is None else generator.manual_seed(seed)
        idx = torch.multinomial(self.weights.cpu(), n, replacement=True,
                                generator=generator)
        return self.actions[idx.to(self.actions.device)]


def prior_count_probs(T, D, n_jumps, eps):
    """Unrestricted truncated-binomial probabilities, before validity rejection."""
    if not isinstance(T, int) or T < 1 or not isinstance(D, int) or not 0 <= D <= T:
        raise ValueError('Require integer T >= 1 and 0 <= D <= T')
    if not isinstance(n_jumps, int) or n_jumps < 1 or not isfinite(eps) or eps <= 0:
        raise ValueError('Require n_jumps >= 1 and finite eps > 0')
    logits = [0.0] + [lgamma(T+1)-lgamma(k+1)-lgamma(T-k+1)
                       + k*log(n_jumps)-k/eps for k in range(1, D+1)]
    return torch.softmax(torch.tensor(logits, dtype=torch.float64), dim=0)


def sample_prior(r_hat, shocks, D, eps, n_samples, generator):
    """Draw exactly from the prior restricted to allowed actions by rejection.

    Inputs are CPU tensors in the same floating dtype as the hedger.
    Rejected whole paths are redrawn, including their jump count.
    """
    T, m = r_hat.numel(), shocks.numel()-1
    probs = prior_count_probs(T, D, m, eps)
    accepted = []
    remaining, attempts = n_samples, 0
    while remaining:
        size = min(remaining, 8192)
        counts = torch.multinomial(probs, size, replacement=True, generator=generator)
        actions = torch.zeros((size, T), dtype=torch.long)
        for k in range(1, D+1):
            rows = torch.where(counts == k)[0]
            if not rows.numel():
                continue
            days = torch.multinomial(torch.ones((len(rows), T)), k,
                                     replacement=False, generator=generator)
            amplitudes = torch.randint(1, m+1, days.shape, generator=generator)
            actions[rows[:, None], days] = amplitudes
        perturbed = r_hat + shocks[actions]
        valid = ((actions == 0) | (perturbed >= MIN_RETURN)).all(dim=1)
        valid &= (torch.isfinite(perturbed) & (perturbed > -1)).all(dim=1)
        kept = actions[valid]
        accepted.append(kept)
        remaining -= len(kept)
        attempts += size
    return torch.cat(accepted), attempts


@torch.no_grad()
def importance_sample(r_hat, shocks, hedger, D, f_scale, lam, eps,
                      n_samples, seed=None, batch_size=4096):
    """Sample N paths from q and reweight to the Gibbs target of exact_target.

    shocks[0] must be zero; other entries are distinct nonzero jump sizes.
    f_scale is supplied externally, identical to exact_target/GFlowNet.
    The caller supplies a frozen deterministic hedger (not trained here).
    Each accepted draw counts as one loss evaluation, including duplicates.
    """
    start = perf_counter()
    for name, value in [('f_scale', f_scale), ('lam', lam), ('eps', eps)]:
        if not isfinite(float(value)) or float(value) <= 0:
            raise ValueError(f'{name} must be finite and positive')
    f_scale, lam, eps = map(float, (f_scale, lam, eps))
    for name, value in [('n_samples', n_samples), ('batch_size', batch_size)]:
        if not isinstance(value, int) or value <= 0:
            raise ValueError(f'{name} must be a positive integer')
    param = next(hedger.parameters())
    r_hat = torch.as_tensor(r_hat, dtype=param.dtype, device='cpu').detach()
    shocks = torch.as_tensor(shocks, dtype=param.dtype, device='cpu').detach()
    if r_hat.ndim != 1 or not r_hat.numel() or not torch.isfinite(r_hat).all() or (r_hat <= -1).any():
        raise ValueError('r_hat must be a finite nonempty vector with returns > -1')
    if (shocks.ndim != 1 or len(shocks) < 2 or not torch.isfinite(shocks).all()
            or shocks[0] != 0 or len(torch.unique(shocks)) != len(shocks)):
        raise ValueError('shocks must contain zero first, then distinct nonzero finite values')
    generator = torch.Generator(device='cpu')
    generator.seed() if seed is None else generator.manual_seed(seed)
    actions, attempts = sample_prior(r_hat, shocks, D, eps, n_samples, generator)
    actions = actions.to(param.device)
    r_hat, shocks = r_hat.to(param.device), shocks.to(param.device)
    losses = torch.cat([hedger.loss(r_hat + shocks[a]) for a in actions.split(batch_size)])
    if losses.shape != (n_samples,) or not torch.isfinite(losses).all():
        raise ValueError('hedger.loss must return one finite loss per path')
    # Subtract a common constant BEFORE scaling, to reduce overflow risk.
    centered = losses.double() - losses.double().max()
    log_weights = centered / f_scale / lam / eps
    weights = torch.softmax(log_weights, dim=0)
    if not torch.isfinite(weights).all():
        raise ValueError('Non-finite importance weights; check loss scale and temperature')
    unique, inverse = torch.unique(actions, dim=0, return_inverse=True)
    unique_weights = weights.new_zeros(len(unique)).scatter_add_(0, inverse, weights)
    return ImportanceResult(actions, losses, weights, unique, unique_weights,
                            float(1 / weights.square().sum()), n_samples, attempts,
                            perf_counter()-start)
