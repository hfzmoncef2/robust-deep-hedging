"""Exact sampler: draws paths from the Gibbs target P* by full enumeration of the allowed paths.

log R(a) comes from target.log_reward, so this sampler has no formula of its own.
Only usable for small budgets (D <= 2 at T = 30 for training). It is the
noise-free reference against which the approximate samplers are compared.
"""

from dataclasses import replace

import torch

from src.adversary import Samples
from src.enumerate_paths import PathCache
from src.samplers.base import Sampler

MAX_PATHS_PER_CALL = 2**18  # bounds the memory of one hedger call


def with_losses(target, f):
    """Same target, whose loss_fn returns the losses f already computed on the paths being scored.

    Lets several temperatures (or a gradient pass) reuse one hedger evaluation; the
    formula of log R stays the one of target.log_reward. Only valid on allowed paths.
    """
    return replace(target, loss_fn=lambda returns: f.detach())


class ExactSampler(Sampler):
    """P*(a) = softmax(target.log_reward) over the allowed paths of each window."""

    def __init__(self):
        self._caches = {}

    def paths(self, r_hat, target):
        """Allowed paths of each window of r_hat (B, T), as a list of (n_b, T) tensors."""
        key = (r_hat.shape[1], target.D, tuple(target.shocks.tolist()))
        if key not in self._caches:
            self._caches[key] = PathCache(key[0], target.D, target.shocks.double())
        return [self._caches[key](w) for w in r_hat]

    @staticmethod
    def stack(r_hat, paths):
        """Window of each path and the paths, concatenated: (sum n_b, T) and (sum n_b, T)."""
        r_rep = torch.cat([w.expand(len(p), -1) for w, p in zip(r_hat, paths)])
        return r_rep, torch.cat(paths)

    def log_target(self, r_hat, target):
        """Allowed paths and log P*(a) of each window, computed in chunks of windows."""
        all_paths, all_log_p = [], []
        n_per_window = max(
            1, MAX_PATHS_PER_CALL // len(self.paths(r_hat[:1], target)[0])
        )
        for chunk in r_hat.split(n_per_window):
            paths = self.paths(chunk, target)
            r_rep, actions = self.stack(chunk, paths)
            log_r = target.log_reward(r_rep, actions).split([len(p) for p in paths])
            all_paths += paths
            all_log_p += [lr - torch.logsumexp(lr, 0) for lr in log_r]
        return all_paths, all_log_p

    def sample(self, r_hat, target):
        """One exact draw from P* per row. Identical rows (a window repeated n times) share one enumeration."""
        windows, inverse = torch.unique(r_hat, dim=0, return_inverse=True)
        paths, log_p = self.log_target(windows, target)
        actions = torch.zeros(r_hat.shape, dtype=torch.long)
        log_prob = torch.zeros(len(r_hat), dtype=r_hat.dtype)
        for u in range(len(windows)):
            rows = (inverse == u).nonzero().squeeze(1)
            k = torch.multinomial(log_p[u].exp(), len(rows), replacement=True)
            actions[rows] = paths[u][k]
            log_prob[rows] = log_p[u][k].to(r_hat.dtype)
        return Samples(actions, log_prob)

    def expected_loss(self, r_hat, target):
        """E_{P*}[f] per window, shape (B,). P* is detached, so the gradient is sum_a P*(a) grad f(a)."""
        paths = self.paths(r_hat, target)
        r_rep, actions = self.stack(r_hat, paths)
        f = target.loss_fn(target.apply(r_rep, actions))
        log_r = with_losses(target, f).log_reward(r_rep, actions)
        sizes = [len(p) for p in paths]
        return torch.stack(
            [
                (torch.softmax(lr, 0) * fb).sum()
                for lr, fb in zip(log_r.split(sizes), f.split(sizes))
            ]
        )
