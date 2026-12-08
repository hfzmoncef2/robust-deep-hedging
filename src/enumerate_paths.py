"""Exact enumeration of the allowed action vectors and exact Gibbs target.

Action 0 means no shock, actions 1..n_jumps index the jump sizes in J.
The number of paths is sum_{k=0}^{D} C(T, k) * n_jumps^k.
"""

from itertools import combinations, product

import numpy as np
import torch

MIN_RETURN = -0.20  # a shocked daily return r_hat_t + a_t cannot fall below -20%


def enumerate_paths(T, D, n_jumps):
    """Return an int array (n_paths, T) of every action vector with at most D jumps."""
    paths = []
    for k in range(D + 1):
        for days in combinations(range(T), k):
            for sizes in product(range(1, n_jumps + 1), repeat=k):
                a = np.zeros(T, dtype=int)
                a[list(days)] = sizes
                paths.append(a)
    return np.array(paths)


def allowed_paths(paths, r_hat, shocks):
    """Keep the paths where every shocked day satisfies r_hat_t + shocks[a_t] >= -20%.

    paths: (n_paths, T) action indices, r_hat: (T,), shocks: (n_jumps + 1,) with shocks[0] = 0.
    Accepts NumPy arrays or torch tensors and returns a torch tensor of the kept paths.
    """
    paths, r_hat, shocks = (torch.as_tensor(x) for x in (paths, r_hat, shocks))
    ok = (paths == 0) | (r_hat + shocks[paths] >= MIN_RETURN)
    return paths[ok.all(dim=1)]


def log_reward(r_hat, paths, shocks, hedger,
               f_scale, lam, eps):

    returns = r_hat + shocks[paths]
    f = hedger.loss(returns)
    n = (paths != 0).sum(dim=-1)

    return (f / f_scale - lam * n) / (lam * eps)


def exact_target(r_hat, paths, shocks, hedger, f_scale, lam, eps):
    """Exact Gibbs target P*(a) = exp(log R(a) - log Z) on the allowed paths of one window.

    log R(a) = (f(a) / f_scale - lam * n(a)) / (lam * eps), with f = hedger.loss = PL^2
    and n(a) the number of jumps. Returns P of shape (n_paths,) and the scalar log Z.
    """
    with torch.no_grad():
        log_R = log_reward(r_hat, paths, shocks,
                           hedger, f_scale, lam, eps)

    log_Z = torch.logsumexp(log_R, dim=0)
    P = torch.exp(log_R - log_Z)

    return P, log_Z
