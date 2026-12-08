"""Symmetric Metropolis-Hastings for one reference return window."""
from dataclasses import dataclass
from math import isfinite, log
from time import perf_counter

import numpy as np
import torch
from src.enumerate_paths import MIN_RETURN


@dataclass
class MCMCResult:
    actions: torch.Tensor
    losses: torch.Tensor
    weights: torch.Tensor
    unique_actions: torch.Tensor
    unique_weights: torch.Tensor
    n_loss_evaluations: int
    n_proposal_attempts: int
    n_invalid: int
    n_noop: int
    acceptance_rate: float
    loss_ess: float
    jump_count_ess: float
    loss_lag1: float
    jump_count_lag1: float
    elapsed_seconds: float
    burn_in: int
    chain_ids: torch.Tensor


def _diagnostics(x):
    """Lag-one correlation and initial-positive-pair ESS, per chain.

    Constant or very short traces return NaN (not evidence of good mixing).
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    x = x - x.mean()
    if n < 4 or not np.any(x):
        return float('nan'), float('nan')
    fft = np.fft.rfft(x, n=2*n)
    ac = np.fft.irfft(fft * fft.conj(), n=2*n)[:n]
    ac /= ac[0]
    total = 0.0
    for k in range(0, n-1, 2):
        pair = ac[k] + ac[k+1]
        if pair <= 0:
            break
        total += pair
    return float(ac[1]), min(float(n), n/max(1., 2*total-1))


def _propose(a, m, swap_prob, rng):
    """Uniform coordinate replacement or uniform pair swap; both symmetric."""
    out = a.copy()
    T = len(a)
    if T > 1 and rng.random() < swap_prob:
        i, j = rng.choice(T, 2, replace=False)
        out[i], out[j] = a[j], a[i]
    else:
        i = rng.integers(T)
        v = rng.integers(m)  # m alternatives out of m+1 actions
        out[i] = v + (v >= a[i])
    return out


@torch.no_grad()
def mcmc_sample(r_hat, shocks, hedger, D, f_scale, lam, eps,
                n_samples, seed=None, burn_in=100, swap_prob=0.2,
                n_chains=1, max_loss_evaluations=None):
    """Return n_samples retained states per chain, or stop at the loss cap.

    Burn-in counts transitions, not evaluations. The cap includes each chain's
    initialization and all burn-in evaluations. Invalid/no-op proposals reuse
    the current loss and remain in the chain. No global loss cache is used.
    For a capped run, use one chain to avoid unequal chain lengths.
    """
    start = perf_counter()
    f_scale, lam, eps = map(float, (f_scale, lam, eps))
    if any(not isfinite(v) or v <= 0 for v in (f_scale, lam, eps)):
        raise ValueError('f_scale, lam and eps must be finite and positive')
    for name, v, minimum in [('n_samples', n_samples, 1), ('burn_in', burn_in, 0), ('n_chains', n_chains, 1)]:
        if not isinstance(v, int) or v < minimum:
            raise ValueError(f'invalid {name}')
    if not 0 <= swap_prob < 1:
        raise ValueError('swap_prob must be in [0, 1) to retain local moves')
    if max_loss_evaluations is not None and (not isinstance(max_loss_evaluations, int) or max_loss_evaluations < 1 or n_chains != 1):
        raise ValueError('loss cap requires a positive integer and one chain')
    p = next(hedger.parameters())
    r = torch.as_tensor(r_hat, dtype=p.dtype, device=p.device).detach()
    s = torch.as_tensor(shocks, dtype=p.dtype, device=p.device).detach()
    if r.ndim != 1 or not r.numel() or not torch.isfinite(r).all() or (r <= -1).any():
        raise ValueError('invalid reference returns')
    if s.ndim != 1 or len(s)<2 or not torch.isfinite(s).all() or s[0]!=0 or len(torch.unique(s))!=len(s):
        raise ValueError('shocks must be zero followed by distinct finite nonzero values')
    T, m = len(r), len(s)-1
    if not isinstance(D, int) or not 0 <= D <= T:
        raise ValueError('require 0 <= D <= T')
    # Use the hedger's dtype for exactly the same boundary comparisons.
    perturbed = r[:, None] + s[None, :]
    valid = ((perturbed >= MIN_RETURN) & (perturbed > -1) & torch.isfinite(perturbed)).cpu().numpy()
    valid[:, 0] = True
    rng = np.random.default_rng(seed)
    evaluations = attempts = invalid = noop = accepted = 0
    all_a, all_f, ids, diagnostics = [], [], [], []

    def evaluate(a):
        nonlocal evaluations
        action = torch.as_tensor(a, dtype=torch.long, device=p.device)
        f = hedger.loss((r+s[action]).unsqueeze(0))
        evaluations += 1
        if f.shape != (1,) or not torch.isfinite(f).all():
            raise ValueError('hedger.loss must return one finite loss per path')
        return float(f.item())

    for chain in range(n_chains):
        a = np.zeros(T, dtype=np.int64)
        f = evaluate(a)
        chain_a, chain_f = [], []
        for step in range(burn_in+n_samples):
            # Stop before another transition when the hard evaluation cap is reached.
            # D=0 is deterministic, so additional states require no evaluation.
            if D and max_loss_evaluations is not None and evaluations >= max_loss_evaluations:
                break
            attempts += 1
            candidate = _propose(a, m, swap_prob, rng)
            k = np.count_nonzero(candidate)
            if np.array_equal(candidate, a):
                noop += 1
            elif k > D or not valid[np.arange(T), candidate].all():
                invalid += 1
            else:
                f_new = evaluate(candidate)
                # Difference of log rewards; avoids exponentiating large losses.
                delta = ((f_new-f)/f_scale/lam - (k-np.count_nonzero(a)))/eps
                if np.isnan(delta):
                    raise ValueError('undefined log acceptance ratio')
                if delta >= 0 or log(max(rng.random(), np.finfo(float).tiny)) < delta:
                    a, f = candidate, f_new
                    accepted += 1
            if step >= burn_in:
                chain_a.append(a.copy())
                chain_f.append(f)
        if not chain_a:
            raise ValueError('loss cap exhausted before any post-burn-in state; reduce burn_in or increase cap')
        all_a.extend(chain_a)
        all_f.extend(chain_f)
        ids.extend([chain]*len(chain_a))
        diagnostics.append((_diagnostics(chain_f), _diagnostics(np.count_nonzero(chain_a, axis=1))))
    actions = torch.as_tensor(np.stack(all_a), device=p.device)
    losses = torch.tensor(all_f, dtype=p.dtype, device=p.device)
    weights = torch.full((len(actions),), 1/len(actions), dtype=torch.float64, device=p.device)
    unique, counts = torch.unique(actions, dim=0, return_counts=True)
    # Independent chain ESS estimates add; undefined diagnostics stay undefined.
    loss_ess = sum(d[0][1] for d in diagnostics)
    jump_ess = sum(d[1][1] for d in diagnostics)
    return MCMCResult(actions, losses, weights, unique, counts.double()/len(actions),
                      evaluations, attempts, invalid, noop, accepted/attempts,
                      loss_ess, jump_ess, float(np.mean([d[0][0] for d in diagnostics])),
                      float(np.mean([d[1][0] for d in diagnostics])), perf_counter()-start,
                      burn_in, torch.tensor(ids, device=p.device))

